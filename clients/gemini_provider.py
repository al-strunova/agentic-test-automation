from google import genai
from google.genai import types
from typing import Dict, Any, List, Callable

from .llm_client import LLMProvider, LLMResponse, FunctionCall, LLMRateLimitError, LLMError


class GeminiProvider(LLMProvider):
    """LLM provider using Google Gemini's native SDK"""

    def __init__(self, api_key: str, model: str):
        super().__init__(api_key, model)
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt: str, json_output: bool = False) -> LLMResponse:
        """Simple text generation using Gemini"""
        config = types.GenerateContentConfig()
        if json_output:
            config = types.GenerateContentConfig(response_mime_type="application/json")

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
                config=config
            )

            text = self._extract_text(response)
            input_tokens, output_tokens = self._extract_usage(response)

            return LLMResponse(
                text=text,
                input_tokens=input_tokens,
                output_tokens=output_tokens
            )

        except Exception as e:
            raise self._map_exception(e)

    def generate_with_tools(
        self,
        prompt: str,
        tool_definitions: List[Dict],
        tool_handler: Callable[[str, Dict], Dict],
        max_iterations: int = 10
    ) -> LLMResponse:
        """Full conversation loop with Gemini function calling"""

        tools = types.Tool(function_declarations=self._translate_tools(tool_definitions))
        config = types.GenerateContentConfig(tools=[tools])

        total_input = 0
        total_output = 0

        try:
            contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config
            )

            input_tokens, output_tokens = self._extract_usage(response)
            total_input += input_tokens
            total_output += output_tokens

            for iteration in range(max_iterations):
                if not response.candidates or not response.candidates[0].content.parts:
                    break

                parts = response.candidates[0].content.parts
                function_calls = [p for p in parts if hasattr(p, 'function_call') and p.function_call]

                if not function_calls:
                    break

                # Append model's response to conversation
                contents.append(response.candidates[0].content)

                # Execute each function call via handler
                function_response_parts = []
                for part in function_calls:
                    func_call = part.function_call
                    name = func_call.name
                    args = dict(func_call.args)

                    print(f" Tool: {name}")
                    print(f" Args: {args}")

                    result = tool_handler(name, args)

                    print(f" Tool {name} completed")

                    function_response_parts.append(
                        types.Part.from_function_response(
                            name=name,
                            response={"result": result}
                        )
                    )

                print()

                # Send results back
                contents.append(types.Content(role="user", parts=function_response_parts))
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config
                )

                input_tokens, output_tokens = self._extract_usage(response)
                total_input += input_tokens
                total_output += output_tokens

            text = self._extract_text(response)

            return LLMResponse(
                text=text,
                input_tokens=total_input,
                output_tokens=total_output
            )

        except Exception as e:
            raise self._map_exception(e)

    # ========== Internal helpers ==========

    def _translate_tools(self, tool_definitions: List[Dict]) -> List[Dict]:
        """Translate standard tool definitions to Gemini format.

        Gemini's function_declarations use the same structure as our
        standard format (name, description, parameters), so no
        transformation is needed.
        """
        return tool_definitions

    def _extract_text(self, response) -> str:
        """Extract text from Gemini response"""
        text = ""
        if response.candidates and response.candidates[0].content.parts:
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'text') and part.text:
                    text += part.text
        return text

    def _extract_usage(self, response) -> tuple:
        """Extract token usage from Gemini response"""
        if not hasattr(response, 'usage_metadata') or not response.usage_metadata:
            return 0, 0
        usage = response.usage_metadata
        return (usage.prompt_token_count or 0, usage.candidates_token_count or 0)

    def _map_exception(self, e: Exception) -> LLMError:
        """Map Gemini exceptions to unified LLM exceptions"""
        error_str = str(e).lower()
        if "429" in str(e) or "quota" in error_str or "rate" in error_str:
            return LLMRateLimitError(str(e))
        return LLMError(str(e))
