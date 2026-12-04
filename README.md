# LLM Market Agent – Gemini Advanced

A Streamlit market research and document Q&A application powered by Google Gemini.
It includes LangChain, LangGraph, RAG, FAISS vector search, Gemini embeddings, and Tavily web search.

## Important
- This project uses **Google Gemini only** for the LLM and embeddings.
- It does not use OpenAI, `ChatOpenAI`, `OpenAIEmbeddings`, `langchain-openai`, or `OPENAI_API_KEY`.
- Tavily is used for live web search. Tavily requires its own API key.

## 1. Requirements
Recommended: Python 3.12 (64-bit), especially on Windows.

## 2. Setup (Windows PowerShell)
Extract the ZIP and open PowerShell inside the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## 3. API keys
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
notepad .env
```
Add your keys:
```env
GEMINI_API_KEY=your_google_ai_studio_key
TAVILY_API_KEY=your_tavily_key
```

Get Gemini key: https://aistudio.google.com/apikey
Get Tavily key: https://tavily.com/

Keep `.env` private. Never upload it to GitHub.

## 4. Run
```powershell
streamlit run app.py
```

## Features
1. Market research using Tavily search and a Gemini-powered LangGraph workflow.
2. Upload PDF/TXT/MD documents.
3. Gemini embeddings create a FAISS vector index.
4. Ask questions against uploaded documents with RAG.

## Notes
- The first document indexing run downloads/uses the Gemini embedding model through the API.
- If you change embedding models, delete `faiss_index/` and rebuild the knowledge base.
- API free-tier quotas and model availability depend on your Google AI Studio account and region.
- Never share API keys or commit `.env`.
