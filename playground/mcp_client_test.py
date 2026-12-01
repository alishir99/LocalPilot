import sys

import anyio
from mcp import Client, StdioServerParameters

server = StdioServerParameters(command=sys.executable, args=["-m", "playground.mcp_server_test"])


async def main():
    async with Client(server) as client:
        tools = await client.list_tools()
        for tool in tools.tools:
            print("TOOL:", tool.name, "-", tool.description)
            print("  input:", tool.input_schema)

        result = await client.call_tool("count_words", {"text": "hello local pilot"})
        print("RESULT:", result.content[0].text)

anyio.run(main)