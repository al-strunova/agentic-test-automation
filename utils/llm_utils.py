# llm_utils.py

class TokenTracker:
    def __init__(self):
        self.total_input = 0
        self.total_output = 0
        self.calls = 0

    def track(self, response, label=""):
        """Track tokens from LLMResponse"""
        input_tokens = response.input_tokens or 0
        output_tokens = response.output_tokens or 0

        self.total_input += input_tokens
        self.total_output += output_tokens
        self.calls += 1

        if label:
            print(f"    [{label}] Tokens: {input_tokens:,} in / {output_tokens:,} out")

        return input_tokens, output_tokens

    def summary(self):
        """Return summary dict"""
        return {
            "llm_calls": self.calls,
            "input_tokens": self.total_input,
            "output_tokens": self.total_output,
            "total_tokens": self.total_input + self.total_output
        }