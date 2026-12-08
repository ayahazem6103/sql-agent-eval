import json
import logging
from typing import AsyncGenerator, List, Optional, Type, TypeVar, cast
from pydantic import BaseModel, SecretStr
import anthropic as anthropic_sdk
from anthropic.types import MessageParam, ToolParam

from ..LLMInterface import LLMInterface, Message, Tool, ToolCall
from ..LLMEnum import MessageSender

logger = logging.getLogger("uvicorn")
T = TypeVar("T", bound=BaseModel)

_ROLE_MAP = {
    MessageSender.USER: "user",
    MessageSender.AI: "assistant",
    MessageSender.SYSTEM: "user",
    MessageSender.TOOL: "user",
}


class AnthropicProvider(LLMInterface):
    def __init__(
        self,
        api_key: SecretStr,
        default_temperature: float = 0,
        default_max_input_tokens: int = 5000,
        default_max_output_tokens: int = 2000,
    ):
        self.api_key = api_key
        self.default_temperature = default_temperature
        self.default_max_input_tokens = default_max_input_tokens
        self.default_max_output_tokens = default_max_output_tokens

        self.generation_model_id: Optional[str] = None
        self.embedding_model_id: Optional[str] = None
        self.embedding_size: Optional[int] = None
        self._tools: List[Tool] = []
        self._client = anthropic_sdk.AsyncAnthropic(api_key=self.api_key.get_secret_value())

    def set_generation_model_id(self, model_id: str) -> bool:
        self.generation_model_id = model_id
        return True

    def set_embedding_model_id(self, model_id: str, embedding_size: int):
        logger.warning("Anthropic does not provide embedding models; embedding is unavailable.")
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def construct_prompt(self, prompt: str, role: MessageSender) -> Message:
        return Message(role=role, content=prompt)

    def _to_anthropic_messages(self, messages: List[Message]) -> List[MessageParam]:
        result: List[MessageParam] = []
        for m in messages:
            if m.role == MessageSender.SYSTEM:
                continue
            role = _ROLE_MAP.get(m.role, "user")
            if role == "user":
                result.append({"role": "user", "content": m.content})
            else:
                result.append({"role": "assistant", "content": m.content})
        return result

    def _extract_system(self, messages: List[Message]) -> Optional[str]:
        parts = [m.content for m in messages if m.role == MessageSender.SYSTEM]
        return "\n".join(parts) if parts else None

    def _resolve_input(
        self, input: "str | List[Message] | Message", role: MessageSender
    ) -> List[Message]:
        if isinstance(input, str):
            return [Message(role=role, content=input)]
        elif isinstance(input, Message):
            return [input]
        return input

    def process_text(self, text: str) -> str:
        return text[: self.default_max_input_tokens].strip()

    def bind_tools(self, tools: List[Tool]) -> bool:
        self._tools = tools
        return True

    async def generate_text(
        self,
        input: "str | List[Message] | Message",
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> Optional[Message]:
        if not self.generation_model_id:
            logger.error("generation model id was not specified.")
            return None

        all_messages = list(history) + self._resolve_input(input, role)
        api_messages = self._to_anthropic_messages(all_messages)
        system = self._extract_system(all_messages)
        mo = max_output_tokens or self.default_max_output_tokens
        try:
            if system:
                response = await self._client.messages.create(
                    model=self.generation_model_id,
                    max_tokens=mo,
                    system=system,
                    messages=api_messages,
                )
            else:
                response = await self._client.messages.create(
                    model=self.generation_model_id,
                    max_tokens=mo,
                    messages=api_messages,
                )
            text_blocks = [b.text for b in response.content if b.type == "text"]
            if not text_blocks:
                logger.error("no text in Anthropic response")
                return None
            return Message(role=MessageSender.AI, content="\n".join(text_blocks))
        except anthropic_sdk.BadRequestError as e:
            logger.error(f"Anthropic bad request: {e.message}")
            return None
        except anthropic_sdk.RateLimitError as e:
            logger.error(f"Anthropic rate limit: {e.message}")
            return None
        except anthropic_sdk.APIStatusError as e:
            logger.error(f"Anthropic API error {e.status_code}: {e.message}")
            return None
        except anthropic_sdk.APIConnectionError as e:
            logger.error(f"Anthropic connection error: {e}")
            return None
        except Exception as e:
            logger.error(f"Anthropic unexpected error: {e}")
            return None

    async def stream_generate_text(
        self,
        input: "str | List[Message] | Message",
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> AsyncGenerator[Optional[str], None]:
        if not self.generation_model_id:
            logger.error("generation model id was not specified.")
            return

        all_messages = list(history) + self._resolve_input(input, role)
        api_messages = self._to_anthropic_messages(all_messages)
        system = self._extract_system(all_messages)
        mo = max_output_tokens or self.default_max_output_tokens
        try:
            if system:
                stream_ctx = self._client.messages.stream(
                    model=self.generation_model_id,
                    max_tokens=mo,
                    system=system,
                    messages=api_messages,
                )
            else:
                stream_ctx = self._client.messages.stream(
                    model=self.generation_model_id,
                    max_tokens=mo,
                    messages=api_messages,
                )
            async with stream_ctx as stream:
                async for text in stream.text_stream:
                    yield text
        except anthropic_sdk.RateLimitError as e:
            logger.error(f"Anthropic rate limit: {e.message}")
            yield None
        except anthropic_sdk.APIStatusError as e:
            logger.error(f"Anthropic API error {e.status_code}: {e.message}")
            yield None
        except anthropic_sdk.APIConnectionError as e:
            logger.error(f"Anthropic connection error: {e}")
            yield None
        except Exception as e:
            logger.error(f"Anthropic unexpected error: {e}")
            yield None

    async def generate_structured_output(
        self,
        input: "str | List[Message] | Message",
        structure: Type[T],
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> Optional[T]:
        if not self.generation_model_id:
            logger.error("generation model id was not specified.")
            return None

        schema_instruction = (
            "Respond ONLY with valid JSON that matches this schema exactly, with no extra text:\n"
            + json.dumps(structure.model_json_schema(), indent=2)
        )
        all_messages = list(history) + self._resolve_input(input, role)
        api_messages = self._to_anthropic_messages(all_messages)
        existing_system = self._extract_system(all_messages)
        system = "\n\n".join(filter(None, [existing_system, schema_instruction]))
        mo = max_output_tokens or self.default_max_output_tokens

        try:
            response = await self._client.messages.create(
                model=self.generation_model_id,
                max_tokens=mo,
                system=system,
                messages=api_messages,
            )
            text_blocks = [b.text for b in response.content if b.type == "text"]
            if not text_blocks:
                logger.error("no text in Anthropic structured response")
                return None
            return structure.model_validate_json("\n".join(text_blocks))
        except anthropic_sdk.BadRequestError as e:
            logger.error(f"Anthropic bad request: {e.message}")
            return None
        except anthropic_sdk.APIStatusError as e:
            logger.error(f"Anthropic API error {e.status_code}: {e.message}")
            return None
        except Exception as e:
            logger.error(f"Anthropic structured output error: {e}")
            return None

    async def stream_generate_structured_output(
        self,
        input: "str | List[Message] | Message",
        structure: Type[T],
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> AsyncGenerator[Optional[T], None]:
        if not self.generation_model_id:
            logger.error("generation model id was not specified.")
            return

        schema_instruction = (
            "Respond ONLY with valid JSON that matches this schema exactly, with no extra text:\n"
            + json.dumps(structure.model_json_schema(), indent=2)
        )
        all_messages = list(history) + self._resolve_input(input, role)
        api_messages = self._to_anthropic_messages(all_messages)
        existing_system = self._extract_system(all_messages)
        system = "\n\n".join(filter(None, [existing_system, schema_instruction]))
        mo = max_output_tokens or self.default_max_output_tokens

        accumulated = ""
        try:
            async with self._client.messages.stream(
                model=self.generation_model_id,
                max_tokens=mo,
                system=system,
                messages=api_messages,
            ) as stream:
                async for text in stream.text_stream:
                    accumulated += text
                    try:
                        parsed = structure.model_validate_json(accumulated)
                        yield cast(T, parsed)
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"Anthropic stream structured output error: {e}")
            yield None

    async def generate_tool_calls(
        self,
        input: "str | List[Message] | Message",
        tools: List[Tool],
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
    ) -> List[ToolCall]:
        if not self.generation_model_id:
            logger.error("generation model id was not specified.")
            return []

        anthropic_tools: List[ToolParam] = cast(
            List[ToolParam],
            [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ],
        )

        all_messages = list(history) + self._resolve_input(input, role)
        api_messages = self._to_anthropic_messages(all_messages)
        system = self._extract_system(all_messages)
        try:
            if system:
                response = await self._client.messages.create(
                    model=self.generation_model_id,
                    max_tokens=self.default_max_output_tokens,
                    system=system,
                    messages=api_messages,
                    tools=anthropic_tools,
                )
            else:
                response = await self._client.messages.create(
                    model=self.generation_model_id,
                    max_tokens=self.default_max_output_tokens,
                    messages=api_messages,
                    tools=anthropic_tools,
                )
            return [
                ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=dict(block.input),  # type: ignore[arg-type]
                )
                for block in response.content
                if block.type == "tool_use"
            ]
        except anthropic_sdk.APIStatusError as e:
            logger.error(f"Anthropic API error {e.status_code}: {e.message}")
            return []
        except Exception as e:
            logger.error(f"Anthropic tool call error: {e}")
            return []

    async def embbede_text(self, text: str, document_type: Optional[str] = None) -> Optional[list]:
        logger.warning("Anthropic does not provide embedding models.")
        return None
