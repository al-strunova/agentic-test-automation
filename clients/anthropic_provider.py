import json
import anthropic
from typing import Dict, Any, List, Callable

import config
from .llm_client import LLMProvider, LLMResponse, FunctionCall, LLMRateLimitError, LLMError


class AnthropicProvider(LLMProvider):
    """LLM provider using Anthropic's native SDK"""

    def __init__(self, api_key: str, model: str):
        super().__init__(api_key, model)
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
        self.client = anthropic.Anthropic(api_key=api_key)

    def generate(self, prompt: str, json_output: bool = False) -> LLMResponse:
        """Simple text generation using Anthropic Claude"""
        if json_output:
            prompt = prompt + "\n\nReturn ONLY valid JSON. No markdown, no extra text."

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=config.ANTHROPIC_MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}]
            )

            text = ""
            for block in response.content:
                if block.type == "text":
                    text += block.text

            return LLMResponse(
                text=text,
                input_tokens=response.usage.input_tokens or 0,
                output_tokens=response.usage.output_tokens or 0
            )

        except anthropic.RateLimitError as e:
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
        """Full conversation loop with Anthropic tool use"""
        tools = self._translate_tools(tool_definitions)
        messages = [{"role": "user", "content": prompt}]
        total_input = 0
        total_output = 0

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=config.ANTHROPIC_MAX_TOKENS,
                messages=messages,
                tools=tools
            )
            total_input += response.usage.input_tokens or 0
            total_output += response.usage.output_tokens or 0

            for iteration in range(max_iterations):
                if response.stop_reason != "tool_use":
                    break

                # Extract tool use blocks
                tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
                if not tool_use_blocks:
                    break

                # Append assistant response
                messages.append({"role": "assistant", "content": response.content})

                # Execute each tool call and build results
                tool_results = []
                for block in tool_use_blocks:
                    name = block.name
                    args = block.input

                    print(f" Tool: {name}")
                    print(f" Args: {args}")

                    result = tool_handler(name, args)

                    print(f" Tool {name} completed")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result)
                    })

                print()

                messages.append({"role": "user", "content": tool_results})

                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=config.ANTHROPIC_MAX_TOKENS,
                    messages=messages,
                    tools=tools
                )
                total_input += response.usage.input_tokens or 0
                total_output += response.usage.output_tokens or 0

            # Extract final text
            text = ""
            for block in response.content:
                if block.type == "text":
                    text += block.text

            return LLMResponse(
                text=text,
                input_tokens=total_input,
                output_tokens=total_output
            )

        except anthropic.RateLimitError as e:
            raise LLMRateLimitError(str(e))
        except Exception as e:
            raise LLMError(str(e))

    def _translate_tools(self, tool_definitions: List[Dict]) -> List[Dict]:
        """Translate standard tool definitions to Anthropic format"""
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["parameters"]
            }
            for tool in tool_definitions
        ]
