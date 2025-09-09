"""Multi-agent system implementation for the speculative planning system."""

import os
import operator
from typing import TypedDict, Annotated, Sequence, List

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation

from .tools import calculator

# 0. Helper function to setup LLM
def setup_langgraph_llm(model_name="llama3-8b-8192", groq_api_key=None):
    """Create a ChatGroq instance."""
    if not groq_api_key:
        groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in environment variables.")

    return ChatGroq(temperature=0, model_name=model_name, groq_api_key=groq_api_key)

# 1. State Definition
class AgentState(TypedDict):
    """
    Represents the state of our multi-agent graph.

    Attributes:
        messages: The conversation history.
        next: The next agent to be called.
        task: The original task description.
    """
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    task: str

# 2. Agent Nodes
def create_general_agent_node(logger, config, tools: List[BaseTool]):
    """Creates a node for the GeneralAgent."""
    llm = setup_langgraph_llm().bind_tools(tools)
    tool_executor = ToolExecutor(tools)

    def general_agent_node(state: AgentState):
        """The node for the GeneralAgent."""
        prompt = f"You are a general-purpose agent. Your task is to help with the following request:\n\n{state['task']}\n\nYou have access to the following tools: {[tool.name for tool in tools]}"
        messages = [HumanMessage(content=prompt)]

        response = llm.invoke(messages)

        if response.tool_calls:
            tool_invocations = []
            for tool_call in response.tool_calls:
                action = ToolInvocation(tool=tool_call["name"], tool_input=tool_call["args"])
                tool_invocations.append(action)

            responses = tool_executor.batch(tool_invocations, max_workers=5)

            tool_messages = []
            for tool_call, res in zip(response.tool_calls, responses):
                tool_messages.append(ToolMessage(content=str(res), tool_call_id=tool_call["id"]))

            return {"messages": tool_messages}
        else:
            return {"messages": [response]}

    return general_agent_node

def create_code_writer_node(logger, config):
    """Creates a node for the CodeWriterAgent."""
    llm = setup_langgraph_llm()
    def code_writer_node(state: AgentState):
        """The node for the CodeWriterAgent."""
        prompt = f"You are an expert code writer. Your task is to write high-quality Python code for the following request:\n\n{state['task']}\n\nPlease provide only the code, without any explanations or markdown formatting."
        response = llm.invoke(prompt)
        return {"messages": [HumanMessage(content=response.content, name="CodeWriterAgent")]}
    return code_writer_node

# 3. Supervisor Node
def create_supervisor_node(logger, config, specialist_agents: List[str]):
    """Creates the supervisor node."""
    llm = setup_langgraph_llm()

    agent_descriptions = {
        "GeneralAgent": "A general-purpose agent that can use tools to answer questions and perform tasks.",
        "CodeWriterAgent": "An expert programmer that writes high-quality Python code."
    }

    available_agents_desc = "\n".join([f"- {agent}: {agent_descriptions[agent]}" for agent in specialist_agents])

    def supervisor_node(state: AgentState):
        """The supervisor node that routes tasks."""
        prompt = f"""You are a supervisor in a multi-agent system. Your role is to analyze the user's request and route it to the appropriate specialist agent.

The user's request is:
{state['task']}

The available specialist agents are:
{available_agents_desc}

Based on the user's request, which agent should be called next?
Respond with the name of the agent to call next. For example: `GeneralAgent`.
If the task is complete, respond with `FINISH`.
"""
        response = llm.invoke(prompt)
        next_agent = response.content.strip()
        return {"next": next_agent, "messages": [HumanMessage(content=f"Routing to {next_agent}", name="Supervisor")]}
    return supervisor_node

# 4. MultiAgentSystem Class
class MultiAgentSystem:
    """
    A multi-agent system that uses a LangGraph graph to orchestrate collaboration
    between a supervisor and specialist agents.
    """

    def __init__(self, logger, encoding=None, config=None):
        self.logger = logger
        self.encoding = encoding
        self.config = config

        # Define the tools and specialist agents
        tools = [calculator]
        specialist_agents = ["GeneralAgent", "CodeWriterAgent"]

        # Create the agents and the supervisor
        general_agent_node = create_general_agent_node(logger, config, tools)
        code_writer_node = create_code_writer_node(logger, config)
        supervisor_node = create_supervisor_node(logger, config, specialist_agents)

        # Define the graph
        workflow = StateGraph(AgentState)

        # Add the nodes
        workflow.add_node("supervisor", supervisor_node)
        workflow.add_node("GeneralAgent", general_agent_node)
        workflow.add_node("CodeWriterAgent", code_writer_node)

        # Define the edges
        workflow.set_entry_point("supervisor")

        conditional_mapping = {agent: agent for agent in specialist_agents}
        conditional_mapping["FINISH"] = END

        workflow.add_conditional_edges(
            "supervisor",
            lambda x: x["next"],
            conditional_mapping,
        )

        for agent in specialist_agents:
            workflow.add_edge(agent, "supervisor")

        # Compile the graph
        self.runnable = workflow.compile()

    async def generate(self, prompt: str, step_number: int) -> str:
        """
        Generates a response using the multi-agent system.
        """
        inputs = {"task": prompt, "messages": [HumanMessage(content=prompt)]}

        final_state = await self.runnable.ainvoke(inputs)

        # The final response is the last message in the state.
        final_response = final_state["messages"][-1]

        if isinstance(final_response.content, str):
            return final_response.content
        else:
            return str(final_response.content)
