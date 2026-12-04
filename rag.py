# import os
# from langchain_community.document_loaders import PyPDFLoader, TextLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
# from langchain_community.vectorstores import FAISS

# DB_DIR = "faiss_index"

# def get_embeddings():
#     return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# def build_vector_store(paths):
#     docs = []
#     for path in paths:
#         if path.lower().endswith(".pdf"):
#             docs.extend(PyPDFLoader(path).load())
#         else:
#             docs.extend(TextLoader(path, encoding="utf-8").load())
#     if not docs:
#         raise ValueError("No readable text found in uploaded documents.")
#     splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
#     chunks = splitter.split_documents(docs)
#     store = FAISS.from_documents(chunks, get_embeddings())
#     store.save_local(DB_DIR)
#     return len(chunks)

# def load_vector_store():
#     if not os.path.isdir(DB_DIR):
#         raise FileNotFoundError("Knowledge base not found")
#     return FAISS.load_local(DB_DIR, get_embeddings(), allow_dangerous_deserialization=True)

# def answer_from_documents(question):
#     store = load_vector_store()
#     docs = store.similarity_search(question, k=4)
#     context = "\n\n".join(d.page_content for d in docs)
#     prompt = f"""Answer using only the context below. If the answer is not present,
# say that the documents do not contain the information. Mention relevant source metadata
# when available.

# Context:
# {context}

# Question: {question}"""
#     response = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0).invoke(prompt)
#     return response.content




import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

DB_DIR = "faiss_index"

# Get Gemini API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Please check your .env file."
    )


# Gemini Embeddings Configuration
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GEMINI_API_KEY
    )


# Build FAISS Vector Store
def build_vector_store(paths):

    docs = []

    for path in paths:

        if path.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())

        else:
            docs.extend(
                TextLoader(path, encoding="utf-8").load()
            )

    if not docs:
        raise ValueError(
            "No readable text found in uploaded documents."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(docs)

    store = FAISS.from_documents(
        chunks,
        get_embeddings()
    )

    store.save_local(DB_DIR)

    return len(chunks)


# Load Existing FAISS Vector Store
def load_vector_store():

    if not os.path.isdir(DB_DIR):
        raise FileNotFoundError(
            "Knowledge base not found. Please upload documents first."
        )

    return FAISS.load_local(
        DB_DIR,
        get_embeddings(),
        allow_dangerous_deserialization=True
    )


# Answer Questions from Uploaded Documents
def answer_from_documents(question):

    store = load_vector_store()

    docs = store.similarity_search(
        question,
        k=4
    )

    if not docs:
        return "No relevant information found in the uploaded documents."

    context = "\n\n".join(
        d.page_content for d in docs
    )

    prompt = f"""
You are a helpful document question-answering assistant.

Answer using only the context below.

Rules:
1. Give clear and accurate answers.
2. Do not invent information.
3. If the answer is not present, say that the documents do not contain the information.
4. Mention source page metadata when available.

Context:
{context}

Question:
{question}

Answer:
"""

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GEMINI_API_KEY,
        temperature=0
    )

    response = llm.invoke(prompt)

    return response.content
