import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

# ✅ Directly setting keys as strings (no .env needed)
os.environ["LANGCHAIN_API_KEY"] = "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"
os.environ["GOOGLE_API_KEY"] = "AIzaSyCLfjE99xSyFUWr5-56KoDjcHXEItrTPTY"
os.environ["LANGCHAIN_PROJECT"] = "Tutorial"
os.environ["LANGCHAIN_TRACING_V2"] = "true"

# 🧠 Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please respond to the user queries."),
    ("user", "Question: {question}")
])

# 🔗 LLM and Chain
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

# 🎛️ UI
st.title("LangChain + Gemini 🔥")
input_text = st.text_input("Ask something...")

if input_text:
    response = chain.invoke({"question": input_text})
    st.write(response)
