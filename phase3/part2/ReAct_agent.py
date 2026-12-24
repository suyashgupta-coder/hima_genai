
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


# 1. Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)


# 2. Create Tool
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


tools = [multiply]


# 3. Create ReAct Agent
agent = create_react_agent(
    model=llm,
    tools=tools
)


# 4. Invoke Agent
result = agent.invoke({
    "messages": [
        ("user", "What is 20 multiplied by 250?")
    ]
})


# 5. Print Answer
print(result["messages"][-1].content)
