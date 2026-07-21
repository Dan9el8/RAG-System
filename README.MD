# RAG-System

A Retrieval-Augmented Generation (RAG) service built with LangChain, FAISS, and FastAPI. It loads a text document, indexes it as vector embeddings, and exposes a `/query/` HTTP endpoint that answers questions using only the content of that document plus an OpenAI language model.

This README documents the project as it's actually built in this repo (LangChain 1.x APIs), not the older `RetrievalQA`-style code some tutorials still show — those imports were removed in recent LangChain versions.

---

## 1. What this project does

1. Loads a text file from disk (`data/my_document.txt`)
2. Splits it into overlapping chunks
3. Converts each chunk into a vector embedding via OpenAI
4. Stores those vectors in a local FAISS index
5. On each API query, retrieves the most relevant chunks and asks an LLM to answer using only that context
6. Returns the answer over an async FastAPI endpoint

---

## 2. Project structure

```
RAG-System/
├── data/
│   └── my_document.txt      # source document(s) to index
├── rag.py                   # RAG pipeline: loading, splitting, embedding, retrieval, generation
├── endpoints.py              # FastAPI routes
├── main.py                   # FastAPI app entry point
├── .env                      # holds OPENAI_API_KEY (never commit this)
└── requirements.txt
```

---

## 3. Prerequisites

- Python 3.10 or later — check with `python --version`
- An OpenAI API key with active billing/quota (embeddings and chat completions both cost money — there is no meaningful free tier)
- pip

---

## 4. Setup — step by step

### Step 1: Create and activate a virtual environment

Keeps this project's dependencies isolated from your system Python.

```bash
python3 -m venv env
source env/bin/activate      # Linux/Mac
env\Scripts\activate         # Windows
```

### Step 2: Install dependencies

```bash
pip install fastapi uvicorn python-dotenv \
    langchain langchain-classic langchain-community langchain-openai langchain-text-splitters \
    openai faiss-cpu
```

Then freeze it for reproducibility:

```bash
pip freeze > requirements.txt
```

**Why so many `langchain-*` packages?** LangChain split its monolithic package into smaller ones (core, community integrations, provider-specific packages, text splitters, and a `langchain-classic` compatibility package for older chain-style APIs like `RetrievalQA`). Each piece of functionality now has its own home instead of living in one giant `langchain` package.

### Step 3: Add your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-openai-api-key
```

Never commit this file — add it to `.gitignore`.

### Step 4: Add your source document

Create `data/my_document.txt` and put whatever text you want the system to answer questions about inside it.

---

## 5. The RAG pipeline — `rag.py` explained

### Load environment variables

```python
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
```

Pulls your API key out of `.env` into a Python variable, so it never has to be hardcoded.

### Load the document

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader(file_path="data/my_document.txt")
documents = loader.load()
```

`TextLoader` reads the file and wraps its content in a `Document` object (text plus metadata like the source path). This is the raw material the rest of the pipeline works on.

### Split into chunks

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
document_chunks = splitter.split_documents(documents)
```

Large documents need to be broken into smaller pieces for two reasons: language models have limited context windows, and retrieval is more precise when it can pull a small, focused chunk instead of an entire document. The `chunk_overlap=50` means each chunk shares 50 characters with its neighbor, so a sentence that happens to fall across a chunk boundary still has surrounding context in at least one of the chunks.

### Generate embeddings and build the vector store

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = OpenAIEmbeddings(openai_api_key=api_key)
vector_store = FAISS.from_documents(document_chunks, embeddings)
```

Each text chunk is converted into a vector — a list of numbers representing its meaning — via an OpenAI embedding model. FAISS then stores those vectors in an index optimized for fast similarity search. This is the step that fails with `openai.RateLimitError: insufficient_quota` if your OpenAI account has no available billing — it's an API call, not a local computation.

### Build the retriever

```python
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)
```

Converts the vector store into something that, given a query, returns the top `k` most similar chunks. `search_type="similarity"` compares the query's embedding against every stored chunk embedding and ranks by closeness; `k=5` caps the result at the five most relevant chunks so the LLM isn't flooded with marginal matches.

### Set up the LLM and the answer-generation chain

```python
from langchain_openai import ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOpenAI(openai_api_key=api_key)

system_prompt = (
    "Use the given context to answer the question. "
    "If you don't know the answer, say you don't know. "
    "Keep the answer concise.\n\n"
    "Context: {context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, question_answer_chain)
```

This replaces the older single-call `RetrievalQA.from_chain_type(...)`, which is deprecated/removed from current LangChain. The modern pattern splits the job into two explicit pieces:

- `create_stuff_documents_chain` — takes retrieved chunks and "stuffs" them all into the prompt template's `{context}` placeholder alongside the user's question
- `create_retrieval_chain` — wires the retriever and the stuff-chain together: given an `{"input": query}`, it first retrieves relevant chunks, then runs them through the stuff-chain to produce an answer

### Query it

```python
query = "Are polar bears in danger?"
response = qa_chain.invoke({"input": query})
print(response["answer"])
```

`invoke` runs retrieval and generation end-to-end. The response is a dictionary containing `answer` (the generated text) and `context` (the source chunks actually used) — printing `response["answer"]` gives just the answer text rather than the whole object.

---

## 6. Exposing it as an API — `endpoints.py` explained, from the top

```python
from fastapi import APIRouter, HTTPException
```

`APIRouter` lets you define a group of related routes in their own file instead of cluttering `main.py` directly — useful once your API grows past a couple of endpoints. `HTTPException` is FastAPI's way of returning proper HTTP error responses (status code + message) instead of letting an unhandled Python exception leak a raw traceback back to the client.

```python
from rag import get_rag_response
```

Imports the async function from `rag.py` that runs the full retrieve-then-generate pipeline for a single query.

```python
router = APIRouter()
```

Creates the router instance that routes get registered on.

```python
@router.get("/query/")
async def query_rag_system(query: str):
```

Declares a `GET /query/` endpoint. FastAPI automatically reads `query` as a query-string parameter (e.g. `/query/?query=Are polar bears in danger?`) because of the type hint. The `async def` means this endpoint can run concurrently with other requests instead of blocking the whole server while it waits on the OpenAI API call.

```python
    try:
        response = await get_rag_response(query)
        return {"query": query, "response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

`await get_rag_response(query)` runs the RAG pipeline and pauses this request (without blocking others) until it finishes. On success, it returns a JSON object pairing the original query with the generated response. On failure — a bad API key, network issue, empty document, etc. — it converts the exception into a proper `500 Internal Server Error` HTTP response with the error message in `detail`, rather than crashing the whole server process.

---

## 7. Wiring it into the app — `main.py`

```python
from fastapi import FastAPI
from endpoints import router

app = FastAPI()
app.include_router(router)
```

Creates the FastAPI application instance and registers every route defined in `endpoints.py` onto it. This is the object Uvicorn actually serves.

---

## 8. Running the server

```bash
uvicorn main:app --reload
```

- `main:app` — look inside `main.py` for an object named `app`
- `--reload` — restart the server automatically whenever you save a code change (development only — drop this flag in production)

Once running, open:

```
http://127.0.0.1:8000/docs
```

FastAPI auto-generates interactive Swagger documentation here. Expand `GET /query/`, click "Try it out," enter a question, and execute — you'll get a live JSON response from your RAG pipeline.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'TextLoader'` | Wrong casing/module | Use `from langchain_community.document_loaders import TextLoader` |
| `ModuleNotFoundError: No module named 'langchain.chains'` | LangChain 1.x removed this module | Install `langchain-classic`, import from there, or migrate to `create_retrieval_chain` |
| `ModuleNotFoundError: No module named 'langchain.text_splitter'` | Moved to its own package | `pip install langchain-text-splitters`, then import from there |
| `openai.RateLimitError: insufficient_quota` | No billing/credit on your OpenAI account | Add a payment method at platform.openai.com/settings/organization/billing |
| Answers seem generic / ignore your document | Chunk size too large, or `k` too small/large | Tune `chunk_size`, `chunk_overlap`, and `search_kwargs["k"]` |

---

## 10. Deployment notes

- **Docker**: package the app, its dependencies, and `.env`-driven config into a container so it behaves identically across machines.
- **Cloud options**: AWS (Elastic Beanstalk / ECS), Heroku, Azure App Service / AKS, or Google Cloud Run / GKE — any of these can run the containerized app and handle scaling and load balancing.
- Before deploying: move away from an in-memory FAISS index rebuilt on every startup if your document set is large — consider persisting the index to disk or using a managed vector database.

---

## 11. Possible extensions

- Support file uploads (PDFs, multiple documents) instead of a single hardcoded text file
- Add conversation memory for follow-up questions (`create_history_aware_retriever`)
- Swap FAISS for a hosted vector database (Pinecone, PGVector, Weaviate) for persistence and multi-user scale
- Add authentication to the `/query/` endpoint before exposing it publicly