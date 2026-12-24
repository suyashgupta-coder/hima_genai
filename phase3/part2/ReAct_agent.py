from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict,Annotated
from langchain.core.messages import HumanMessage,SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langchain.core.tools import tool 
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition 

# 1. INITIALIZE LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

class AgenetState(TypedDict):
    messages:Annotated[list,add_messages]

@tool
def multiply(a:int ,b:int) ->int:
    """Multiply two numbers and return the result"""
    return a*b 

tools=[multiply]
llm_with_tools= llm.bind_tools(tools)

def agent(state:AgenetState):
    res= llm_with_tools.invoke(
        [
            SystemMessage(
                content="You are a helpful assistant."
                "Use the calculatoe=r tool for multiplication"
            )
        ] + [state['messages']]
    
    )
    return{"messages":[res]}

builder = StateGraph(AgenetState)
builder.add_node("agent",agent)
builder.add_node("tools",ToolNode(tools))

builder.add_edge(START,"agent")

builder.add_conditional_edges("agent",tools_condition)
builder.add_edge("tools","agent")

builder.compile()

result= graph.invoke({
    "messages":[
        HumanMessage(content="What is 20 multiplyed 250?")
    ]
})
print(result["messages"][-1].text)