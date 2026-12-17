from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI 
from langchain_tavily import TavilySearch 
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage,ToolMessage

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0)


memo =[]

@tool
def create_task(task:str) ->str:
    """Create and save a new task."""
    memo.append(task)
    return f"Task created:{task}"

@tool
def show_tasks() -> str:
    """Show all saved tasks"""
    return str(memo)

web_search= TavilySearch(max_results=3)

#registring all tools

tools =[web_search,create_task,show_tasks]

#tool binding
llm_with_tools =llm.bind_tools(tools)

question =input("Ask question:")
messages=[HumanMessage(content=question)]

#tool calling
res = llm_with_tools.invoke(messages)
print("Tool calls:",res.tool_calls)
