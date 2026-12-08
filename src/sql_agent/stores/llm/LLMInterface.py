from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional, Type, TypeVar
from pydantic import BaseModel
from .LLMEnum import MessageSender

T = TypeVar("T", bound=BaseModel)


@dataclass
class Message:
    role: MessageSender
    content: str


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON schema


class LLMInterface(ABC):
    @abstractmethod
    def set_generation_model_id(self, model_id: str) -> Optional[bool]:
        pass

    @abstractmethod
    def set_embedding_model_id(self, model_id: str, embedding_size: int):
        pass

    @abstractmethod
    def construct_prompt(self, prompt: str, role: MessageSender) -> Message:
        pass

    @abstractmethod
    def bind_tools(self, tools: List[Tool]) -> bool:
        pass

    @abstractmethod
    async def generate_text(
        self,
        input: str | List[Message] | Message,
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> Optional[Message]:
        pass

    @abstractmethod
    async def stream_generate_text(
        self,
        input: str | List[Message] | Message,
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> AsyncGenerator[Optional[str], None]:
        yield None

    @abstractmethod
    async def generate_structured_output(
        self,
        input: str | List[Message] | Message,
        structure: Type[T],
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> Optional[T]:
        pass

    @abstractmethod
    async def stream_generate_structured_output(
        self,
        input: str | List[Message] | Message,
        structure: Type[T],
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
        max_output_tokens: int = 2000,
        temperature: float = 0,
    ) -> AsyncGenerator[Optional[T], None]:
        yield None

    @abstractmethod
    async def embbede_text(self, text: str, document_type: Optional[str] = None) -> Optional[list]:
        pass

    @abstractmethod
    async def generate_tool_calls(
        self,
        input: str | List[Message] | Message,
        tools: List[Tool],
        role: MessageSender = MessageSender.USER,
        history: List[Message] = [],
    ) -> List[ToolCall]:
        pass
