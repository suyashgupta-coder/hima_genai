from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph,START,END
from typing import TypedDict



# 1. INITIALIZE LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


class CompanyState(TypedDict):
    company:str
    finance:str
    marketing:str 
    tech:str    
    summary:str    

def finance_agent(state:CompanyState):
    res =llm.invoke(
        f"""Analyse the financial aspects of {state['company']}"""
    )
    return {"finance":res.text}

def marketing_agent(state:CompanyState):
    res =llm.invoke(
        f"""Analyse the marketing aspects of {state['company']}"""
    )
    return {"marketing":res.text}

def tech_agent(state:CompanyState):
    res =llm.invoke(
        f"""Analyse the technology aspects of {state['company']}"""
    )
    return {"tech":res.text}

def summary_agent(state:CompanyState):
    res = llm.invoke(
        f"""
            You are a senior analyst.
            Combine the finance ,marketing and tech reports for {state['company']}.
            Provide a single summary paragraph.
            Finance : {state['finance']}
            Marketing : {state['marketing']}
            Tech : {state['tech']}
            """
    )
    return {"summary":res.text}

builder= StateGraph(CompanyState)

builder.add_node("finance",finance_agent)
builder.add_node("marketing",marketing_agent)
builder.add_node("tech",tech_agent)
builder.add_node("summary",summary_agent)

builder.add_edge(START,"finance")
builder.add_edge(START,"marketing")
builder.add_edge(START,"tech")
builder.add_edge("finance","summary")
builder.add_edge("marketing","summary")
builder.add_edge("tech","summary")
builder.add_edge("summary",END)

graph = builder.compile()

result = graph.invoke({
    "company":"Amazon",
    "finance":"",
    "marketing":"",
    "tech":"",
    "summary":""
})

print(result["summary"])