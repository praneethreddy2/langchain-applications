import streamlit as st
import os
import time

from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS

#  Initialize LLM
llm = ChatGroq(
    model="llama3-8b-8192",
    api_key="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"
)

#  Embedding model
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

os.environ["USER_AGENT"] = "my-langchain-groq-app"

#  Web loading and Vector creation
if "vector" not in st.session_state:
    loader = WebBaseLoader("https://docs.smith.langchain.com/")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    final_documents = splitter.split_documents(docs)

    vectors = FAISS.from_documents(final_documents, embedding_model)

    #  Save to session state
    st.session_state.vector = vectors
    st.session_state.docs = docs

#  UI Title
st.title("Chat with LangChain Docs (Groq-Powered)")

#  Prompt template
prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.
    <context>
    {context}
    </context>
    Question: {input}
    """
)

#  Chains
document_chain = create_stuff_documents_chain(llm, prompt_template)
retriever = st.session_state.vector.as_retriever()
retrieval_chain = create_retrieval_chain(retriever, document_chain)

#  Input box
user_input = st.text_input("Ask something about LangChain Docs:")

#  Run the chain
if user_input:
    start = time.process_time()
    response = retrieval_chain.invoke({"input": user_input})
    end = time.process_time()

    st.write(f"🕒 Response Time: {end - start:.2f}s")
    st.subheader("Answer:")
    st.write(response['answer'])

    with st.expander("🔍 Context Documents"):
        for i, doc in enumerate(response["context"]):
            st.markdown(f"**Chunk {i+1}:**")
            st.write(doc.page_content)
            st.write("---")
