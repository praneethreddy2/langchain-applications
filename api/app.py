from flask import Flask, request, jsonify
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableLambda, RunnableMap
import os

app = Flask(__name__)

os.environ["GROQ_API_KEY"] = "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"  # Replace with your key

llm = ChatGroq(model_name="llama3-8b-8192")

@app.route('/')
def home():
    return " Groq Flask server is running!"

@app.route('/chat/invoke', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        topic = data['input']['topic']
        
        prompt = ChatPromptTemplate.from_template("Write a short essay on {topic}")
        chain = prompt | llm
        response = chain.invoke({"topic": topic})

        return jsonify({"output": {"content": response.content}})
    
    except Exception as e:
        print(" ERROR:", e)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host="127.0.0.1", port=5000)
