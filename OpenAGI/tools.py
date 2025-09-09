"""Tools for the LangGraph agent."""

from langchain_core.tools import tool

@tool
def calculator(a: int, b: int) -> int:
    """A simple calculator tool that adds two integers."""
    return a + b

# You can add more tools here, for example a search tool:
#
# from langchain_community.tools import DuckDuckGoSearchRun
#
# search = DuckDuckGoSearchRun()
