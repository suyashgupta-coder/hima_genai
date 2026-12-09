
import gradio as gr
from rag import answer


# Chat function
def chat(message, history):

    response = answer(
        question=message,
        history=history
    )

    return response


# Suggested questions
examples = [
    "What is the past revenue?",
    "What is the total revenue?",
    "Compare revenue for the last 3 years.",
    "What is the company's sales growth?",
    "Give me a financial summary."
]


# Gradio UI
demo = gr.ChatInterface(
    fn=chat,

    title="🤖 AI Financial Chatbot",

    description="""
    Ask questions about company financial information.

    **Powered by:**
    - Amazon Bedrock Knowledge Base (RAG)
    - Google Gemini (LLM)
    """,

    examples=examples,

    chatbot=gr.Chatbot(
        height=500,
        type="messages",
        allow_tags=False,
        placeholder="Ask me anything about company financial data!"
    ),

    textbox=gr.Textbox(
        placeholder="Ask your question here...",
        container=False,
        scale=7
    ),

    submit_btn="Send"
)


# Launch application
if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
