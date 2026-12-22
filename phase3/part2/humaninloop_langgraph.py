from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


# 1. INITIALIZE LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


# 2. STATE
class EmailState(TypedDict):
    topic: str
    draft: str
    approved: str
    status: str


# 3. NODES
def create_email(state: EmailState):
    res = llm.invoke(
        f"""Write a professional email about {state["topic"]}"""
    )
    return {"draft": res.text}


def human_approval(state: EmailState):
    decision = interrupt(
        f"""Review this email draft and reply yes or no:\n\n{state['draft']}"""
    )
    return {"approved": str(decision).strip().lower()}


def send_email(state: EmailState):
    if state["approved"] == "yes":
        print("Approved. Email would be sent here.")
        return {"status": "Approved - ready to send"}
    else:
        print("Email rejected. Nothing was sent.")
        return {"status": "Rejected - not sent"}


# 4. BUILD GRAPH
builder = StateGraph(EmailState)
builder.add_node("create_email", create_email)
builder.add_node("human_approval", human_approval)
builder.add_node("send_email", send_email)

builder.add_edge(START, "create_email")
builder.add_edge("create_email", "human_approval")
builder.add_edge("human_approval", "send_email")
builder.add_edge("send_email", END)

# A checkpointer is required for interrupt/resume.
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {
    "configurable": {
        "thread_id": "email_demo_001"
    }
}

# 5. FIRST RUN: runs until interrupt() pauses the graph
paused_result = graph.invoke(
    {
        "topic": "meeting schedule",
        "draft": "",
        "approved": "",
        "status": ""
    },
    config=config
)

# Show the draft that is waiting for approval
print(paused_result["__interrupt__"][0].value)
print("\nThe graph is paused. Check the draft above.")
decision = input("Approve? Type yes or no: ").strip().lower()

# 6. RESUME: same config, so the same thread continues
final_result = graph.invoke(
    Command(resume=decision),
    config=config
)
print(final_result["status"])