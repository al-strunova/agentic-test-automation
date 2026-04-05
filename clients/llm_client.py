from dataclasses import dataclass, field
from typing import Dict, Any, List, Callable, Optional
from abc import ABC, abstractmethod


# ========== Custom Exceptions ==========

class LLMError(Exception):
    """Base exception for LLM provider errors"""
    pass


class LLMRateLimitError(LLMError):
    """Raised when provider returns a rate limit / quota error"""
    pass


# ========== Response Types ==========

@dataclass
class FunctionCall:
    """A single function/tool call from the LLM"""
    name: str
    args: Dict[str, Any]


@dataclass
class LLMResponse:
    """Unified response from any LLM provider"""
    text: str = ""
    function_calls: List[FunctionCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def has_function_calls(self):
        return len(self.function_calls) > 0


# ========== Provider Interface ==========

class LLMProvider(ABC):
    """Base class for LLM providers.

    Each provider implements its own conversation loop natively,
    using the provider's SDK directly (no LangChain).
    """

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    @abstractmethod
    def generate(self, prompt: str, json_output: bool = False) -> LLMResponse:
        """Simple text generation (for judge, revision, validation).

        Args:
            prompt: The user prompt
            json_output: If True, request JSON-formatted output

        Returns:
            LLMResponse with text and token counts

        Raises:
            LLMRateLimitError: On rate limit / quota exceeded
            LLMError: On other provider errors
        """
        pass

    @abstractmethod
    def generate_with_tools(
        self,
        prompt: str,
        tool_definitions: List[Dict],
        tool_handler: Callable[[str, Dict], Dict],
        max_iterations: int = 10
    ) -> LLMResponse:
        """Full conversation loop with function calling.

        Each provider implements its own loop natively:
        - Sends prompt + tool schemas in provider's format
        - When LLM returns function calls, executes them via tool_handler
        - Sends results back in provider's native format
        - Repeats until LLM returns final text (no more function calls)

        Args:
            prompt: The user prompt
            tool_definitions: Tool schemas in standard format:
                [{"name": str, "description": str, "parameters": {JSON Schema}}]
            tool_handler: Callback fn(name, args) -> result dict
            max_iterations: Max tool call rounds

        Returns:
            LLMResponse with final text and accumulated token counts

        Raises:
            LLMRateLimitError: On rate limit / quota exceeded
            LLMError: On other provider errors
        """
        pass


# ========== Factory ==========

def create_provider(provider: Optional[str] = None) -> LLMProvider:
    """Create an LLM provider instance based on config.

    Args:
        provider: Override provider name. If None, reads from config.LLM_PROVIDER.

    Returns:
        Configured LLMProvider instance
    """
    import config

    provider = provider or config.LLM_PROVIDER

    if provider == "gemini":
        from .gemini_provider import GeminiProvider
        return GeminiProvider(api_key=config.GEMINI_API_KEY, model=config.GEMINI_MODEL)
    elif provider == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(api_key=config.OPENAI_API_KEY, model=config.OPENAI_MODEL)
    elif provider == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(api_key=config.ANTHROPIC_API_KEY, model=config.ANTHROPIC_MODEL)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Supported: gemini, openai, anthropic")
