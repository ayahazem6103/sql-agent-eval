import json
import logging
from typing import AsyncGenerator, Dict, List, Optional, Type, TypeVar, cast
from pydantic import BaseModel, SecretStr
from google import genai
from google.genai import types
from google.genai.errors import ClientError, APIError

from ..LLMInterface import LLMInterface, Message, Tool, ToolCall
from ..LLMEnum import MessageSender

logger = logging.getLogger("uvicorn")
T = TypeVar("T", bound=BaseModel)

ROLE_MAP: Dict[MessageSender, str] = {
    MessageSender.USER: "user",
    MessageSender.AI: "model",
    MessageSender.SYSTEM: "user",
    MessageSender.TOOL: "user",
}


class GoogleGeminiProvider(LLMInterface):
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
        self._client = genai.Client(api_key=self.api_key.get_secret_value())

    def set_generation_model_id(self, model_id: str) -> bool:
        self.generation_model_id = model_id
        return True

    def set_embedding_model_id(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def construct_prompt(self, prompt: str, role: MessageSender) -> Message:
        return Message(role=role, content=prompt)

    def _to_genai_contents(self, messages: List[Message]) -> List[types.Content]:
        contents = []
        for m in messages:
            if m.role == MessageSender.SYSTEM:
                continue
            role = ROLE_MAP.get(m.role, "user")
            contents.append(
                types.Content(role=role, parts=[types.Part(text=m.content)])
            )
        return contents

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

    def _build_config(
        self,
        temperature: float,
        max_output_tokens: int,
        system_instruction: Optional[str] = None,
    ) -> types.GenerateContentConfig:
        if system_instruction:
            return types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                system_instruction=system_instruction,
            )
        return types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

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
        contents = self._to_genai_contents(all_messages)
        system_instruction = self._extract_system(all_messages)
        config = self._build_config(
            temperature or self.default_temperature,
            max_output_tokens or self.default_max_output_tokens,
            system_instruction,
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self.generation_model_id,
                contents=contents,
                config=config,
            )
            if not response.text:
                logger.error("empty response from Gemini")
                return None
            return Message(role=MessageSender.AI, content=response.text)
        except ClientError as e:
            logger.error(f"Gemini ClientError: {e}")
            return None
        except APIError as e:
            logger.error(f"Gemini APIError: {e}")
            return None
        except Exception as e:
            logger.error(f"Gemini unexpected error: {e}")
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
        contents = self._to_genai_contents(all_messages)
        system_instruction = self._extract_system(all_messages)
        config = self._build_config(
            temperature or self.default_temperature,
            max_output_tokens or self.default_max_output_tokens,
            system_instruction,
        )
        try:
            async for chunk in await self._client.aio.models.generate_content_stream(
                model=self.generation_model_id,
                contents=contents,
                config=config,
            ):
                if chunk.text:
                    yield chunk.text
        except ClientError as e:
            logger.error(f"Gemini ClientError: {e}")
            yield None
        except APIError as e:
            logger.error(f"Gemini APIError: {e}")
            yield None
        except Exception as e:
            logger.error(f"Gemini unexpected error: {e}")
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

        all_messages = list(history) + self._resolve_input(input, role)
        contents = self._to_genai_contents(all_messages)
        system_instruction = self._extract_system(all_messages)
        t = temperature or self.default_temperature
        mo = max_output_tokens or self.default_max_output_tokens
        if system_instruction:
            config = types.GenerateContentConfig(
                temperature=t, max_output_tokens=mo,
                response_mime_type="application/json", response_schema=structure,
                system_instruction=system_instruction,
            )
        else:
            config = types.GenerateContentConfig(
                temperature=t, max_output_tokens=mo,
                response_mime_type="application/json", response_schema=structure,
            )
        try:
            response = await self._client.aio.models.generate_content(
                model=self.generation_model_id,
                contents=contents,
                config=config,
            )
            if not response.text:
                logger.error("empty structured response from Gemini")
                return None
            return structure.model_validate_json(response.text)
        except ClientError as e:
            logger.error(f"Gemini ClientError: {e}")
            return None
        except APIError as e:
            logger.error(f"Gemini APIError: {e}")
            return None
        except Exception as e:
            logger.error(f"Gemini structured output error: {e}")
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

        all_messages = list(history) + self._resolve_input(input, role)
        contents = self._to_genai_contents(all_messages)
        system_instruction = self._extract_system(all_messages)
        t = temperature or self.default_temperature
        mo = max_output_tokens or self.default_max_output_tokens
        if system_instruction:
            config = types.GenerateContentConfig(
                temperature=t, max_output_tokens=mo,
                response_mime_type="application/json", response_schema=structure,
                system_instruction=system_instruction,
            )
        else:
            config = types.GenerateContentConfig(
                temperature=t, max_output_tokens=mo,
                response_mime_type="application/json", response_schema=structure,
            )
        accumulated = ""
        try:
            async for chunk in await self._client.aio.models.generate_content_stream(
                model=self.generation_model_id,
                contents=contents,
                config=config,
            ):
                if chunk.text:
                    accumulated += chunk.text
                    try:
                        parsed = structure.model_validate_json(accumulated)
                        yield cast(T, parsed)
                    except Exception:
                        continue
        except ClientError as e:
            logger.error(f"Gemini ClientError: {e}")
            yield None
        except APIError as e:
            logger.error(f"Gemini APIError: {e}")
            yield None
        except Exception as e:
            logger.error(f"Gemini stream structured output error: {e}")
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

        genai_tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=t.name,
                        description=t.description,
                        parameters=types.Schema.model_validate(t.parameters),
                    )
                ]
            )
            for t in tools
        ]

        all_messages = list(history) + self._resolve_input(input, role)
        contents = self._to_genai_contents(all_messages)
        system_instruction = self._extract_system(all_messages)
        if system_instruction:
            config = types.GenerateContentConfig(tools=genai_tools, system_instruction=system_instruction)
        else:
            config = types.GenerateContentConfig(tools=genai_tools)
        try:
            response = await self._client.aio.models.generate_content(
                model=self.generation_model_id,
                contents=contents,
                config=config,
            )
            tool_calls = []
            for candidate in response.candidates or []:
                if not candidate.content:
                    continue
                for part in candidate.content.parts or []:
                    if part.function_call:
                        fc = part.function_call
                        fc_id: str = fc.id or fc.name or ""
                        fc_name: str = fc.name or ""
                        tool_calls.append(
                            ToolCall(
                                id=fc_id,
                                name=fc_name,
                                arguments=dict(fc.args) if fc.args else {},
                            )
                        )
            return tool_calls
        except ClientError as e:
            logger.error(f"Gemini ClientError: {e}")
            return []
        except APIError as e:
            logger.error(f"Gemini APIError: {e}")
            return []
        except Exception as e:
            logger.error(f"Gemini tool call error: {e}")
            return []

    async def embbede_text(self, text: str, document_type: Optional[str] = None) -> Optional[list]:
        if not self.embedding_model_id:
            logger.error("embedding model id was not specified.")
            return None
        try:
            response = await self._client.aio.models.embed_content(
                model=self.embedding_model_id,
                contents=text,
            )
            if not response.embeddings:
                return None
            return response.embeddings[0].values
        except Exception as e:
            logger.error(f"Gemini embedding error: {e}")
            return None
