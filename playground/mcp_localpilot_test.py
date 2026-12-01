import sys

import anyio
from mcp import Client, StdioServerParameters

server = StdioServerParameters(command=sys.executable, args=["-m", "localpilot.mcp_server"])


async def main():
    async with Client(server) as client:
        tools = await client.list_tools()
        print("TOOLS:", [tool.name for tool in tools.tools])

        result = await client.call_tool("search_documents", {"query": "Volvo operating income 2025"})
        print("SEARCH:", result.content[0].text[:300], "...")

        result = await client.call_tool("open_file", {"path": "C:/Windows/System32/calc.exe"})
        print("OPEN:", result.content[0].text)


anyio.run(main)