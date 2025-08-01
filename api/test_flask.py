from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

import os
os.environ["GROQ_API_KEY"] = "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"

llm = ChatGroq(model_name="llama3-8b-8192")
prompt = ChatPromptTemplate.from_template("Write a short essay on {topic}")

chain = prompt | llm
response = chain.invoke({"topic": "Artificial Intelligence"})

print(response.content)
