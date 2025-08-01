import requests
import streamlit as st

def get_groq_response(input_text):
    try:
        response = requests.post(
            "http://127.0.0.1:5000/chat/invoke",
            json={"input": {"topic": input_text}},
            timeout=15  # add timeout for safety
        )
        return response.json()["output"]["content"]
    except Exception as e:
        return f"Error: {e}"

st.title('LangChain Demo with Groq API')
input_text = st.text_input("Write an essay on:")

if input_text:
    result = get_groq_response(input_text)
    st.write(result)
