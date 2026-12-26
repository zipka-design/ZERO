from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from contextlib import AsyncExitStack
from mcp.client import Client

class MCPManager:
    def __init__(self):
        self.sessions = {}
        self.stack = AsyncExitStack()

    async def connect(self, server_name, command, args):
        params = StdioServerParameters(
            command=command,
            args=args
        )
        read, write = await self.stack.enter_async_context(stdio_client(params))
        session = await self.stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        self.sessions[server_name] = session

    async def connect_local(self, server_name, server):
        session = await self.stack.enter_async_context(Client(server))
        self.sessions[server_name] = session

    async def get_tools(self):
        result = []
        for server_name, session in self.sessions.items():
            tools = await session.list_tools()
            for tool in tools.tools:
                result.append({
                    "name": f"{server_name}.{tool.name}",
                    "description": tool.description,
                    "server_name": server_name,
                    "original_name": tool.name,
                    "inputSchema": tool.input_schema
                })
        return result

    async def call_tool(self, name, arguments):
        server, tool = name.split(".", 1)
        res = await self.sessions[server].call_tool(tool, arguments=arguments or {})
        return res.model_dump(mode="json", exclude_none=True)

    async def close(self):
        await self.stack.aclose()