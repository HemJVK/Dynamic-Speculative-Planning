"""LangGraph agent implementation for the speculative planning system."""

import os
from typing import TypedDict, Annotated, Sequence
import operator

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation

from .agents import BaseAgent
from .tools import calculator

# 1. Define the state for the graph
class GraphState(TypedDict):
    """
    Represents the state of our graph. This state is passed between nodes.

    Attributes:
        messages: The conversation history, which is a sequence of BaseMessage objects.
                  The `operator.add` annotation tells LangGraph to append new messages
                  to this list rather than overwriting it.
    """
    messages: Annotated[Sequence[BaseMessage], operator.add]


class LangGraphAgent(BaseAgent):
    """
    An agent that uses a LangGraph graph to generate responses.
    This agent is designed to be a drop-in replacement for the other agents
    in this project, and it uses a stateful graph to manage the conversation
    flow, tool execution, and model calls.
    """

    def __init__(self, assistant: ChatGroq, logger, encoding=None, config=None):
        """
        Initializes the LangGraphAgent.

        Args:
            assistant: A ChatGroq instance that will be used as the LLM.
            logger: A logger instance for logging messages.
            encoding: The encoding to use for token counting.
            config: The configuration object.
        """
        super().__init__(assistant, logger, encoding, config)

        # 2. Bind tools to the LLM
        # This allows the LLM to know about the tools and how to call them.
        tools = [calculator]
        self.assistant = assistant.bind_tools(tools)

        # 3. Initialize the tool executor
        # This will be used to execute the tools called by the LLM.
        self.tool_executor = ToolExecutor(tools)

        # 4. Define the nodes for the graph

        # This node decides whether to continue the graph execution or end it.
        def should_continue(state: GraphState) -> str:
            """
            Determines the next step in the graph.
            If the last message contains tool calls, it returns "continue".
            Otherwise, it returns "end".
            """
            messages = state["messages"]
            last_message = messages[-1]
            if not last_message.tool_calls:
                return "end"
            else:
                return "continue"

        # This node calls the LLM to get the next response.
        def call_model(state: GraphState) -> dict:
            """
            Calls the LLM with the current conversation history.
            The response from the LLM is added to the state.
            """
            messages = state["messages"]
            response = self.assistant.invoke(messages)
            return {"messages": [response]}

        # This node executes the tools called by the LLM.
        def call_tool(state: GraphState) -> dict:
            """
            Executes the tools called in the last message.
            The responses from the tools are added to the state as ToolMessage objects.
            """
            messages = state["messages"]
            last_message = messages[-1]

            tool_invocations = []
            for tool_call in last_message.tool_calls:
                action = ToolInvocation(
                    tool=tool_call["name"],
                    tool_input=tool_call["args"],
                )
                tool_invocations.append(action)

            responses = self.tool_executor.batch(tool_invocations, max_workers=5)

            tool_messages = []
            for tool_call, response in zip(last_message.tool_calls, responses):
                tool_messages.append(
                    ToolMessage(content=str(response), tool_call_id=tool_call["id"])
                )

            return {"messages": tool_messages}

        # 5. Define the graph
        workflow = StateGraph(GraphState)

        # Add the nodes to the graph.
        workflow.add_node("agent", call_model)
        workflow.add_node("action", call_tool)

        # Set the entrypoint for the graph. The first node to be called is "agent".
        workflow.set_entry_point("agent")

        # Add a conditional edge. After the "agent" node is called, the `should_continue`
        # function is executed to decide which node to call next.
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "continue": "action",  # If should_continue returns "continue", call the "action" node.
                "end": END,             # If should_continue returns "end", finish the graph execution.
            },
        )

        # Add a normal edge from the "action" node back to the "agent" node.
        # This creates a loop where the agent can call tools and then go back to the model.
        workflow.add_edge("action", "agent")

        # 6. Compile the graph into a runnable LangChain object.
        self.runnable = workflow.compile()

    async def generate(self, prompt: str, step_number: int) -> str:
        """
        Generates a response using the LangGraph agent.
        This method is called by the SpeculativePlanner.
        """

        # The input to the graph is a dictionary with the initial state.
        inputs = {"messages": [HumanMessage(content=prompt)]}

        # We run the graph until it finishes and get the final state.
        final_state = await self.runnable.ainvoke(inputs)

        # The final response is the last message in the state that is not a tool call.
        # We iterate backwards to find the last message from the assistant.
        for message in reversed(final_state["messages"]):
            if not message.tool_calls:
                if isinstance(message.content, str):
                    return message.content
                else:
                    # Handle cases where content is not a simple string if necessary
                    return str(message.content)

        # This should not be reached if the graph is designed correctly.
        return "No response generated."
