from mcp.server import MCPServer 

mcp = MCPServer("Playground")

@mcp.tool()
def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


if __name__ == "__main__":
    mcp.run()