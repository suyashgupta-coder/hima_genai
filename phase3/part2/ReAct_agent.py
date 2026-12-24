
from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Annotated

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# 1. INITIALIZE LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)


# 2. DEFINE STATE
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# 3. CREATE TOOL
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers and return the result."""
    return a * b


tools = [multiply]


# 4. BIND TOOLS WITH LLM
llm_with_tools = llm.bind_tools(tools)


# 5. CREATE AGENT NODE
def agent(state: AgentState):

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. "
            "Use the multiply tool whenever multiplication is required."
        )
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {"messages": [response]}


# 6. CREATE GRAPH
builder = StateGraph(AgentState)


# 7. ADD NODES
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))


# 8. ADD EDGES
builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")


# 9. COMPILE GRAPH
graph = builder.compile()


# 10. INVOKE GRAPH
result = graph.invoke({
    "messages": [
        HumanMessage(content="What is 20 multiplied by 250?")
    ]
})


# 11. PRINT FINAL ANSWER
print(result["messages"][-1].content)
