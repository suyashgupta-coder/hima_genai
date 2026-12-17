from dotenv import load_dotenv
load_dotenv()

from langchain_tavily import TavilySearch 


web_search= TavilySearch(max_results=3)
res =web_search.invoke({
    "query":"Lastest Gen Ai developments"
})
print(res)
