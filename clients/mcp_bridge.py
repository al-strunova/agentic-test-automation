import os
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from google import genai


class MCPBridge:
    """
    Generic MCP bridge that works with any MCP server.
    Connects to an MCP server, fetches tools, and provides execution interface.
    """

    def __init__(self, server_name, command, args, env_vars=None):
        """
        Initialize MCP bridge for a specific server.

        Args:
            server_name: Human-readable name (e.g., "github", "slack", "postgres")
            command: Command to run server (e.g., "npx", "/path/to/server")
            args: List of arguments for the command
            env_vars: Dict of environment variables to pass to server
                     (merged with os.environ)

        Example:
            github_mcp = MCPBridge(
                server_name="github",
                command="npx",
                args=["-y", "@modelcontextprotocol/server-github"],
                env_vars={"GITHUB_PERSONAL_ACCESS_TOKEN": "..."}
            )
        """
        self.server_name = server_name
        self.command = command
        self.args = args
        self.env_vars = env_vars or {}

        self.exit_stack = AsyncExitStack()
        self.session = None
        self.tools_map = {}

    async def __aenter__(self):
        """Async context manager entry"""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.cleanup()

    async def connect(self):
        """Start MCP server and establish session"""
        server_params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env={
                **os.environ,
                **self.env_vars  # Merge with custom env vars
            }
        )

        try:
            # Connect via stdio
            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            read, write = stdio_transport
            self.session = await self.exit_stack.enter_async_context(
                ClientSession(read, write)
            )

            await self.session.initialize()
            print(f"[MCP:{self.server_name}] Connected")

        except Exception as e:
            print(f"[MCP:{self.server_name}] Connection failed: {e}")
            raise

    async def get_gemini_tools(self):
        """Fetch MCP tools and convert to Gemini format"""
        if not self.session:
            await self.connect()

        try:
            result = await self.session.list_tools()
            gemini_declarations = []

            for tool in result.tools:
                # Store full tool object for reference
                self.tools_map[tool.name] = tool

                # Clean schema - remove fields Gemini doesn't accept
                cleaned_schema = self._clean_schema(tool.inputSchema)

                # Convert to Gemini Declaration
                gemini_declarations.append(genai.types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters=cleaned_schema
                ))

            print(f"[MCP:{self.server_name}] Loaded {len(gemini_declarations)} tools")
            return genai.types.Tool(function_declarations=gemini_declarations)

        except Exception as e:
            print(f"[MCP:{self.server_name}] Failed to get tools: {e}")
            raise

    def _clean_schema(self, schema):
        """
        Recursively clean MCP schema to be compatible with Gemini.
        Removes fields like 'additionalProperties' from ALL nested levels.
        """
        if not isinstance(schema, dict):
            return schema

        cleaned = schema.copy()

        # 1. Remove forbidden fields at this level
        # 'title' and 'default' are strictly optional and can sometimes confuse the API validation
        fields_to_remove = [
            '$schema', '$id', '$defs', 'definitions',
            'additionalProperties', 'additional_properties',
            'title', 'default'
        ]
        for field in fields_to_remove:
            cleaned.pop(field, None)

        # 2. Recurse into 'properties' (standard objects)
        if 'properties' in cleaned and isinstance(cleaned['properties'], dict):
            cleaned['properties'] = {
                k: self._clean_schema(v)
                for k, v in cleaned['properties'].items()
            }

        # 3. Recurse into 'items' (arrays)
        if 'items' in cleaned:
            if isinstance(cleaned['items'], dict):
                cleaned['items'] = self._clean_schema(cleaned['items'])
            elif isinstance(cleaned['items'], list):
                cleaned['items'] = [self._clean_schema(i) for i in cleaned['items']]

        # 4. Recurse into 'allOf', 'anyOf', 'oneOf' (unions/intersections)
        for key in ['allOf', 'anyOf', 'oneOf', 'any_of', 'all_of', 'one_of']:
            if key in cleaned and isinstance(cleaned[key], list):
                cleaned[key] = [self._clean_schema(i) for i in cleaned[key]]

        return cleaned

    async def call_tool(self, name, arguments):
        """Execute tool via MCP"""
        if not self.session:
            raise RuntimeError(f"MCP Session not initialized for {self.server_name}")

        try:
            print(f"[MCP:{self.server_name}] Executing: {name}")

            result = await self.session.call_tool(name, arguments)

            # Extract text content from result
            output = ""
            for content in result.content:
                if content.type == 'text':
                    output += content.text

            if not output:
                print(f"[MCP:{self.server_name}] Warning: No text content returned")

            return output

        except Exception as e:
            print(f"[MCP:{self.server_name}] Tool execution failed for {name}: {e}")
            raise

    async def cleanup(self):
        """Clean up resources"""
        try:
            await self.exit_stack.aclose()
            print(f"[MCP:{self.server_name}] Disconnected")
        except Exception as e:
            print(f"[MCP:{self.server_name}] Cleanup error: {e}")