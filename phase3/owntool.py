from langchain_core.tools import tool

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

result1=create_task.invoke({
    "task":"Learn tool binding,tool callling,tool exceution"
})
print(result1)

result2=show_tasks.invoke({})
print("\n",result2)