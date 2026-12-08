import json
import logging
from typing import AsyncGenerator, Dict, List, Optional, Type, TypeVar, cast
from pydantic import BaseModel, SecretStr
from openai import AsyncOpenAI, APIConnectionError, RateLimitError, APIStatusError
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)

from ..LLMInterface import LLMInterface, Message, Tool, ToolCall
from ..LLMEnum import MessageSender

logger = logging.getLogger("uvicorn")
T = TypeVar("T", bound=BaseModel)

ROLE_MAP: Dict[MessageSender, str] = {
    MessageSender.USER: "user",
    MessageSender.AI: "assistant",
    MessageSender.SYSTEM: "system",
    MessageSender.TOOL: "tool",
}


class OpenAIGbtProvider(LLMInterface):
    def __init__(
        self,
        api_key: SecretStr,
        default_temperature: float = 0,
        default_max_input_tokens: int = 3000,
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
        self._client = AsyncOpenAI(api_key=self.api_key.get_secret_value())

    def set_generation_model_id(self, model_id: str) -> bool:
        self.generation_model_id = model_id
        return True

    def set_embedding_model_id(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def construct_prompt(self, prompt: str, role: MessageSender) -> Message:
        return Message(role=role, content=prompt)

    def _to_openai_messages(self, messages: List[Message]) -> List[ChatCompletionMessageParam]:
        return cast(
            List[ChatCompletionMessageParam],
            [{"role": ROLE_MAP.get(m.role, "user"), "content": m.content} for m in messages],
        )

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

        messages = list(history) + self._resolve_input(input, role)
        try:
            response = await self._client.chat.completions.create(
                model=self.generation_model_id,
                messages=self._to_openai_messages(messages),
                max_tokens=max_output_tokens or self.default_max_output_tokens,
                temperature=temperature if temperature is not None else self.default_temperature,
            )
        except APIConnectionError as e:
            logger.error(f"OpenAI connection error: {e}")
            return None
        except RateLimitError as e:
            logger.error(f"OpenAI rate limit error: {e}")
            return None
        except APIStatusError as e:
            logger.error(f"OpenAI API error {e.status_code}: {e.message}")
            return None
        except Exception as e:
            logger.error(f"OpenAI unexpected error: {e}")
            return None

        content = response.choices[0].message.content
        if not content:
            logger.error("empty response from OpenAI")
            return None
        return Message(role=MessageSender.AI, content=content)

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

        messages = list(history) + self._resolve_input(input, role)
        try:
            stream = await self._client.chat.completions.create(
                model=self.generation_model_id,
                messages=self._to_openai_messages(messages),
                max_tokens=max_output_tokens or self.default_max_output_tokens,
                temperature=temperature if temperature is not None else self.default_temperature,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except APIConnectionError as e:
            logger.error(f"OpenAI connection error: {e}")
            yield None
        except RateLimitError as e:
            logger.error(f"OpenAI rate limit error: {e}")
            yield None
        except APIStatusError as e:
            logger.error(f"OpenAI API error {e.status_code}: {e.message}")
            yield None
        except Exception as e:
            logger.error(f"OpenAI unexpected error: {e}")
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

        messages = list(history) + self._resolve_input(input, role)
        try:
            response = await self._client.beta.chat.completions.parse(
                model=self.generation_model_id,
                messages=self._to_openai_messages(messages),
                response_format=structure,
                max_tokens=max_output_tokens or self.default_max_output_tokens,
                temperature=temperature if temperature is not None else self.default_temperature,
            )
            parsed = response.choices[0].message.parsed
            if parsed is None:
                logger.error("structured output parsing returned None")
                return None
            return cast(T, parsed)
        except APIConnectionError as e:
            logger.error(f"OpenAI connection error: {e}")
            return None
        except RateLimitError as e:
            logger.error(f"OpenAI rate limit error: {e}")
            return None
        except APIStatusError as e:
            logger.error(f"OpenAI API error {e.status_code}: {e.message}")
            return None
        except Exception as e:
            logger.error(f"OpenAI structured output error: {e}")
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

        messages = list(history) + self._resolve_input(input, role)
        accumulated = ""
        try:
            async with self._client.beta.chat.completions.stream(
                model=self.generation_model_id,
                messages=self._to_openai_messages(messages),
                response_format=structure,
                max_tokens=max_output_tokens or self.default_max_output_tokens,
                temperature=temperature if temperature is not None else self.default_temperature,
            ) as stream:
                async for event in stream:
                    if hasattr(event, "type") and event.type == "content.delta":
                        accumulated += getattr(event, "delta", "") or ""
                        try:
                            parsed = structure.model_validate_json(accumulated)
                            yield cast(T, parsed)
                        except Exception:
                            continue
        except Exception as e:
            logger.error(f"OpenAI stream structured output error: {e}")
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

        openai_tools: List[ChatCompletionToolParam] = cast(
            List[ChatCompletionToolParam],
            [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ],
        )

        messages = list(history) + self._resolve_input(input, role)
        try:
            response = await self._client.chat.completions.create(
                model=self.generation_model_id,
                messages=self._to_openai_messages(messages),
                tools=openai_tools,
                tool_choice="auto",
            )
            choice = response.choices[0]
            if not choice.message.tool_calls:
                return []
            result: List[ToolCall] = []
            for tc in choice.message.tool_calls:
                from openai.types.chat import ChatCompletionMessageToolCall
                if isinstance(tc, ChatCompletionMessageToolCall):
                    result.append(ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments),
                    ))
            return result
        except Exception as e:
            logger.error(f"OpenAI tool call error: {e}")
            return []

    async def embbede_text(self, text: str, document_type: Optional[str] = None) -> Optional[list]:
        if not self.embedding_model_id:
            logger.error("embedding model id was not specified.")
            return None
        try:
            response = await self._client.embeddings.create(
                model=self.embedding_model_id,
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"OpenAI embedding error: {e}")
            return None
