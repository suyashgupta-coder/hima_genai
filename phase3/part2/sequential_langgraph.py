
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph,START,END
from typing import TypedDict



# 1. INITIALIZE LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)


class BlogState(TypedDict):
    topic: str
    research:str 
    blog:str 
    review:str 

def research_agent(state:BlogState):
    response = llm.invoke(
        f"Research this topic in simple points:{state['topic']}"
    )
    return {"research": response.text}

def writer_agent(state:BlogState):
    response =llm.invoke(
        f"Write a blog unsing this research: {state['research']}"
    )  
    return  {"blog":response.text}

def reviewer_agent(state:BlogState):
    response=llm.invoke(
        f"Review this blog and suggest improvements in needed :{state['blog']}"
    )
    return{'review':response.text}

builder =StateGraph(BlogState)
builder.add_node("research",research_agent)
builder.add_node("writer",writer_agent)
builder.add_node("reviewer",reviewer_agent)

builder.add_edge(START,"research")
builder.add_edge("research","writer")
builder.add_edge("writer","reviewer")
builder.add_edge("reviewer",END)

    
graph =builder.compile()

result = graph.invoke({
    "topic":"Langgraph",
    "research":"",
    "blog":"",
    "review":""
})

print("Research",result["research"])
print("Blog",result["blog"])
print("Review",result["review"])