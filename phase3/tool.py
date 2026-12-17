
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage


# 1. INITIALIZE LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)


# 2. CREATE CUSTOM TOOLS
memo = []

@tool
def create_task(task: str) -> str:
    """Create and save a new task."""
    memo.append(task)
    return f"Task created: {task}"


@tool
def show_tasks() -> str:
    """Show all saved tasks."""
    return str(memo)


# 3. CREATE WEB SEARCH TOOL
web_search = TavilySearch(max_results=3)


# 4. REGISTER ALL TOOLS
tools = [web_search, create_task, show_tasks]

tool_map = {tool.name: tool for tool in tools}


# 5. TOOL BINDING
llm_with_tools = llm.bind_tools(tools)


# 6. TAKE USER INPUT
question = input("Ask question: ")

messages = [HumanMessage(content=question)]


# 7. TOOL CALLING
response = llm_with_tools.invoke(messages)

print("\nTool calls:", response.tool_calls)


# 8. TOOL EXECUTION
if response.tool_calls:

    messages.append(response)

    for call in response.tool_calls:

        name = call["name"]
        args = call["args"]
        call_id = call["id"]

        selected_tool = tool_map[name]

        result = selected_tool.invoke(args)

        print(f"\nTool executed: {name}")
        print("Tool result:", result)

        # Send tool result back to LLM
        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call_id
            )
        )


    # 9. FINAL RESPONSE
    final_response = llm.invoke(messages)

    print("\nFinal Answer:", final_response.text)

else:
    print("\nFinal Answer:", response.text)
