from enum import Enum


class LLMProviderName(Enum):
    GOOGLE_GEMINI = "google_genai"
    OPEN_AI = "openai"
    ANTHROPIC = "anthropic"


class MessageSender(Enum):
    USER = "USER"
    AI = "AI"
    SYSTEM = "SYSTEM"
    TOOL = "TOOL"


class GoogleGeminiModelEnums(Enum):
    # Gemini 4 family (current flagship)
    GEMINI_4_CARBON = "gemini-4-carbon"       # flagship reasoning
    GEMINI_4_NEON = "gemini-4-neon"           # fast frontier
    GEMINI_4_HYDROGEN = "gemini-4-hydrogen"   # everyday / agentic
    # Gemini 3.x family
    GEMINI_3_8_FLASH = "gemini-3.8-flash"
    GEMINI_3_6_FLASH = "gemini-3.6-flash"
    GEMINI_3_5_FLASH_LITE = "gemini-3.5-flash-lite"
    GEMINI_3_1_FLASH_LITE = "gemini-3.1-flash-lite"
    # Gemini 2.5 (still served)
    GEMINI_2_5_FLASH_LITE = "gemini-2.5-flash-lite"
    # Embeddings
    GEMINI_EMBEDDING_2 = "gemini-embedding-2"
    GEMINI_EMBEDDING_001 = "gemini-embedding-001"


class OpenAIModelEnum(Enum):
    # Reasoning
    O3 = "o3"
    O3_MINI = "o3-mini"
    O4_MINI = "o4-mini"
    # GPT-4o family
    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"
    # GPT-4.1 family
    GPT_4_1 = "gpt-4.1"
    GPT_4_1_MINI = "gpt-4.1-mini"
    GPT_4_1_NANO = "gpt-4.1-nano"
    # Embeddings
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"
    TEXT_EMBEDDING_3_SMALL = "text-embedding-3-small"
    TEXT_EMBEDDING_ADA_002 = "text-embedding-ada-002"


class AnthropicModelEnum(Enum):
    # Claude Fable 5 family (most capable)
    CLAUDE_FABLE_5_2 = "claude-fable-5-2"
    CLAUDE_FABLE_5_1 = "claude-fable-5-1"
    CLAUDE_FABLE_5 = "claude-fable-5"
    # Claude Opus 5 family
    CLAUDE_OPUS_5_5 = "claude-opus-5-5"
    CLAUDE_OPUS_5 = "claude-opus-5"
    CLAUDE_OPUS_4_8 = "claude-opus-4-8"
    CLAUDE_OPUS_4_7 = "claude-opus-4-7"
    CLAUDE_OPUS_4_6 = "claude-opus-4-6"
    # Claude Sonnet 5 family
    CLAUDE_SONNET_5_5 = "claude-sonnet-5-5"
    CLAUDE_SONNET_5 = "claude-sonnet-5"
    CLAUDE_SONNET_4_6 = "claude-sonnet-4-6"
    # Claude Haiku family
    CLAUDE_HAIKU_5_5 = "claude-haiku-5-5"
    CLAUDE_HAIKU_4_5 = "claude-haiku-4-5"
