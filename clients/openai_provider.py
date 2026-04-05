import json
from openai import OpenAI, RateLimitError
from typing import Dict, Any, List, Callable

from .llm_client import LLMProvider, LLMResponse, FunctionCall, LLMRateLimitError, LLMError


class OpenAIProvider(LLMProvider):
    """LLM provider using OpenAI's native SDK"""

    def __init__(self, api_key: str, model: str):
        super().__init__(api_key, model)
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        self.client = OpenAI(api_key=api_key)

    def generate(self, prompt: str, json_output: bool = False) -> LLMResponse:
        """Simple text generation using OpenAI"""
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if json_output:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(**kwargs)
            return LLMResponse(
                text=response.choices[0].message.content or "",
                input_tokens=response.usage.prompt_tokens or 0,
                output_tokens=response.usage.completion_tokens or 0
            )
        except RateLimitError as e:
            raise LLMRateLimitError(str(e))
        except Exception as e:
            raise LLMError(str(e))

    def generate_with_tools(
        self,
        prompt: str,
        tool_definitions: List[Dict],
        tool_handler: Callable[[str, Dict], Dict],
        max_iterations: int = 10
    ) -> LLMResponse:
        """Full conversation loop with OpenAI function calling"""
        tools = self._translate_tools(tool_definitions)
        messages = [{"role": "user", "content": prompt}]
        total_input = 0
        total_output = 0

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools
            )
            total_input += response.usage.prompt_tokens or 0
            total_output += response.usage.completion_tokens or 0

            for iteration in range(max_iterations):
                message = response.choices[0].message

                if not message.tool_calls:
                    break

                # Append assistant message with tool calls
                messages.append(message)

                # Execute each tool call
                for tool_call in message.tool_calls:
                    name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)

                    print(f" Tool: {name}")
                    print(f" Args: {args}")

                    result = tool_handler(name, args)

                    print(f" Tool {name} completed")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result)
                    })

                print()

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools
                )
                total_input += response.usage.prompt_tokens or 0
                total_output += response.usage.completion_tokens or 0

            return LLMResponse(
                text=response.choices[0].message.content or "",
                input_tokens=total_input,
                output_tokens=total_output
            )

        except RateLimitError as e:
            raise LLMRateLimitError(str(e))
        except Exception as e:
            raise LLMError(str(e))

    def _translate_tools(self, tool_definitions: List[Dict]) -> List[Dict]:
        """Translate standard tool definitions to OpenAI format"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"]
                }
            }
            for tool in tool_definitions
        ]
