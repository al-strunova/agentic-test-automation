import os
import re
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from utils.sanitize import SECRET_PATTERNS as _SECRET_PATTERNS


class MCPSessionError(RuntimeError):
    """MCP transport is dead (server crashed, pipe closed). Reconnect required."""


class MCPToolError(RuntimeError):
    """MCP tool returned isError=True (tool-level failure, transport is fine)."""


_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore (all |the )?previous (instructions|prompts)"),
    re.compile(r"(?i)disregard (all |the )?prior"),
    re.compile(r"(?i)you are now"),
    re.compile(r"(?i)new system prompt"),
    re.compile(r"<\|im_(start|end)\|>"),
    re.compile(r"(?im)^\s*(system|assistant)\s*:"),
]

_RATE_LIMIT_PATTERNS = [
    re.compile(r"(?i)api rate limit exceeded"),
    re.compile(r"(?i)secondary rate limit"),
    re.compile(r"(?i)abuse detection"),
]


class MCPBridge:
    """
    Provider-agnostic MCP client bridge over stdio transport.

    Returns tools in the standard {name, description, parameters} format
    that GeminiProvider/OpenAIProvider/AnthropicProvider._translate_tools
    already understand.
    """

    def __init__(self, server_name, command, args, env_vars=None,
                 allowed_tools=None, max_output_chars=50_000):
        """
        Initialize MCP bridge for a specific server.

        Args:
            server_name: Human-readable name (e.g., "github", "slack", "postgres")
            command: Command to run server (e.g., "npx", "/path/to/server")
            args: List of arguments for the command
            env_vars: Dict of environment variables to pass to server
                     (merged with os.environ)
            allowed_tools: Optional iterable of tool names to expose.
                If None, all tools registered by the server are exposed.
            max_output_chars: Soft cap on tool output length before truncation.

        Example:
            github_mcp = MCPBridge(
                server_name="github",
                command="npx",
                args=["-y", "@modelcontextprotocol/server-github"],
                env_vars={"GITHUB_PERSONAL_ACCESS_TOKEN": "..."},
                allowed_tools=["get_file_contents", "create_pull_request"],
            )
        """
        self.server_name = server_name
        self.command = command
        self.args = args
        self.env_vars = env_vars or {}
        self.allowed_tools = set(allowed_tools) if allowed_tools else None
        self.max_output_chars = max_output_chars

        self.exit_stack = AsyncExitStack()
        self.session = None
        self.tools_map = {}
        self._alive = False

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.cleanup()

    async def connect(self):
        """Start MCP server and establish session"""
        server_params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env={
                **os.environ,
                **self.env_vars
            }
        )

        try:
            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            read, write = stdio_transport
            self.session = await self.exit_stack.enter_async_context(
                ClientSession(read, write)
            )

            await self.session.initialize()
            self._alive = True
            print(f"[MCP:{self.server_name}] Connected")

        except Exception as e:
            print(f"[MCP:{self.server_name}] Connection failed: {e}")
            raise

    async def list_tools(self):
        """
        Fetch MCP tools in the standard provider-agnostic format.

        Returns:
            List of {"name": str, "description": str, "parameters": dict}
            ready to be passed to any LLMProvider.generate_with_tools().
        """
        if not self.session:
            await self.connect()

        try:
            result = await self.session.list_tools()
        except Exception as e:
            self._alive = False
            raise MCPSessionError(
                f"[MCP:{self.server_name}] list_tools failed (server may have crashed): {e}"
            ) from e

        standard_tools = []
        skipped = 0
        for tool in result.tools:
            if self.allowed_tools is not None and tool.name not in self.allowed_tools:
                skipped += 1
                continue
            self.tools_map[tool.name] = tool
            standard_tools.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": self._clean_schema(tool.inputSchema),
            })

        if skipped:
            print(f"[MCP:{self.server_name}] Filtered out {skipped} tool(s) not in allowlist")
        print(f"[MCP:{self.server_name}] Loaded {len(standard_tools)} tools")
        return standard_tools

    def _clean_schema(self, schema):
        """
        Recursively strip schema fields that Gemini's strict validator rejects.
        OpenAI and Anthropic tolerate the cleaned form, so this is safe to
        apply unconditionally.
        """
        if not isinstance(schema, dict):
            return schema

        cleaned = schema.copy()

        fields_to_remove = [
            '$schema', '$id', '$defs', 'definitions',
            'additionalProperties', 'additional_properties',
            'title', 'default'
        ]
        for field in fields_to_remove:
            cleaned.pop(field, None)

        if 'properties' in cleaned and isinstance(cleaned['properties'], dict):
            cleaned['properties'] = {
                k: self._clean_schema(v)
                for k, v in cleaned['properties'].items()
            }

        if 'items' in cleaned:
            if isinstance(cleaned['items'], dict):
                cleaned['items'] = self._clean_schema(cleaned['items'])
            elif isinstance(cleaned['items'], list):
                cleaned['items'] = [self._clean_schema(i) for i in cleaned['items']]

        for key in ['allOf', 'anyOf', 'oneOf', 'any_of', 'all_of', 'one_of']:
            if key in cleaned and isinstance(cleaned[key], list):
                cleaned[key] = [self._clean_schema(i) for i in cleaned[key]]

        return cleaned

    def _sanitize_output(self, name: str, text: str) -> str:
        """
        Treat tool output as untrusted external data.

        1. Detect rate-limit text and raise instead of feeding it to the LLM.
        2. Redact common secret formats (AWS, GitHub, JWT, etc.).
        3. Strip obvious prompt-injection patterns.
        4. Truncate above max_output_chars with a visible marker.
        5. Wrap in delimiters; system prompt should mark these as untrusted data.
        """
        for pat in _RATE_LIMIT_PATTERNS:
            if pat.search(text):
                raise MCPToolError(
                    f"[MCP:{self.server_name}] Rate limited on {name}: {text[:200]}"
                )

        for label, pat in _SECRET_PATTERNS.items():
            text = pat.sub(f"[REDACTED:{label}]", text)

        for pat in _INJECTION_PATTERNS:
            text = pat.sub("[REDACTED-SUSPECTED-INJECTION]", text)

        if len(text) > self.max_output_chars:
            text = text[: self.max_output_chars] + f"\n[TRUNCATED at {self.max_output_chars} chars]"

        return f'<tool_result tool="{name}" trusted="false">\n{text}\n</tool_result>'

    async def call_tool(self, name, arguments):
        """
        Execute an MCP tool.

        Raises:
            MCPSessionError: transport is dead (server crashed mid-session).
            MCPToolError:    server returned isError=True for this call.

        Non-text content blocks are skipped with a warning rather than
        silently dropped.
        """
        if not self.session or not self._alive:
            raise MCPSessionError(
                f"[MCP:{self.server_name}] Session not alive — reconnect required"
            )

        try:
            print(f"[MCP:{self.server_name}] Executing: {name}")
            result = await self.session.call_tool(name, arguments)
        except Exception as e:
            self._alive = False
            raise MCPSessionError(
                f"[MCP:{self.server_name}] call_tool({name}) failed (server may have crashed): {e}"
            ) from e

        text_parts = []
        skipped = 0
        for content in (result.content or []):
            if getattr(content, 'type', None) == 'text':
                text_parts.append(content.text)
            else:
                skipped += 1

        if skipped:
            print(
                f"[MCP:{self.server_name}] Warning: skipped {skipped} "
                f"non-text content block(s) from {name}"
            )

        output = "".join(text_parts)

        if getattr(result, 'isError', False):
            raise MCPToolError(
                f"[MCP:{self.server_name}] Tool {name} returned error: "
                f"{output or '(no message)'}"
            )

        if not output:
            print(f"[MCP:{self.server_name}] Warning: No text content returned from {name}")
            return ""

        return self._sanitize_output(name, output)

    async def cleanup(self):
        """Clean up resources"""
        try:
            await self.exit_stack.aclose()
            self._alive = False
            print(f"[MCP:{self.server_name}] Disconnected")
        except Exception as e:
            print(f"[MCP:{self.server_name}] Cleanup error: {e}")


def build_mcp_bridge(name, servers=None):
    """
    Construct an MCPBridge from a server spec dict.

    Args:
        name: Server name (key in the servers dict, e.g. "github").
        servers: Optional dict of server specs. Defaults to config.MCP_SERVERS.

    Returns:
        An unconnected MCPBridge. Use it as an async context manager.

    Example:
        async with build_mcp_bridge("github") as gh:
            tools = await gh.list_tools()
    """
    import config
    servers = servers if servers is not None else config.MCP_SERVERS
    if name not in servers:
        raise KeyError(f"No MCP server configured under name '{name}'")
    return MCPBridge(server_name=name, **servers[name])