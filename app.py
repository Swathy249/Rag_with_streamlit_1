import os
import streamlit as st

from retriever import Retriever
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings


st.set_page_config(page_title="RAG Chatbot")

os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]


@st.cache_resource
def load_rag():
    llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
) 

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = FAISS.load_local(
    "faiss_index_new",
    embeddings,
    allow_dangerous_deserialization=True 
)

    return Retriever(llm, vectorstore)

retriever = load_rag()


st.title("Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input():
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    print("Prompt:", prompt)
    with st.chat_message("assistant"):
        answer = retriever.get_answer(prompt)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
