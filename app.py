import os
import streamlit as st
from dotenv import load_dotenv

# Load local .env when running locally. On Streamlit Community Cloud,
# copy values from st.secrets into the environment before importing modules
# that read API keys during import.
load_dotenv()
for key in ("GEMINI_API_KEY", "TAVILY_API_KEY"):
    if not os.getenv(key):
        try:
            secret_value = st.secrets.get(key)
        except Exception:
            secret_value = None
        if secret_value:
            os.environ[key] = str(secret_value)

from config import validate_config
from rag import build_vector_store, load_vector_store, answer_from_documents
from agents import run_market_agent
from web_search import search_web
from utils import save_uploaded_files
st.set_page_config(page_title="LLM Market Agent", page_icon="📊", layout="wide")
st.title("📊 LLM Market Agent – Gemini Advanced")
st.caption("Gemini + LangChain + LangGraph + RAG + FAISS + Tavily")

try:
    validate_config()
except Exception as exc:
    st.error(str(exc))
    st.info("Create a .env file from .env.example and add your Gemini and Tavily API keys.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Choose mode", ["Market Research Agent", "Chat with Documents"])
    st.markdown("---")
    st.caption("Uses Google Gemini only. No OpenAI API is used.")
    st.caption("Add GEMINI_API_KEY and TAVILY_API_KEY in .env.")

if mode == "Market Research Agent":
    st.subheader("Market research")
    topic = st.text_input("Enter company, product, industry, or market", placeholder="Example: Electric vehicle market in India")
    question = st.text_area("What do you want to know?", "Analyze market size, key competitors, trends, opportunities, and risks.")
    if st.button("Run Market Research", type="primary", disabled=not topic.strip()):
        with st.spinner("Searching the web and preparing your report..."):
            results = search_web(f"{topic}. {question}")
            report = run_market_agent(topic, question, results)
        st.markdown(report)
        with st.expander("View Tavily search results"):
            for item in results:
                st.markdown(f"**{item.get('title', 'Result')}**")
                st.write(item.get("content", ""))
                if item.get("url"):
                    st.markdown(f"[Source]({item['url']})")

else:
    st.subheader("Chat with your documents (RAG)")
    uploaded = st.file_uploader("Upload PDF, TXT, or Markdown files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Build / Update Knowledge Base", type="primary", disabled=not uploaded):
            paths = save_uploaded_files(uploaded)
            with st.spinner("Reading documents and creating Gemini embeddings..."):
                count = build_vector_store(paths)
            st.success(f"Knowledge base created from {count} text chunks.")
    with c2:
        if st.button("Clear chat"):
            st.session_state.doc_chat = []
    if "doc_chat" not in st.session_state:
        st.session_state.doc_chat = []
    for msg in st.session_state.doc_chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    prompt = st.chat_input("Ask a question about your uploaded documents")
    if prompt:
        st.session_state.doc_chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                answer = answer_from_documents(prompt)
            except FileNotFoundError:
                answer = "Please upload documents and click **Build / Update Knowledge Base** first."
            st.markdown(answer)
        st.session_state.doc_chat.append({"role": "assistant", "content": answer})
