# rag_api.py

from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

app = FastAPI(title="Indian Law RAG (Stable)")

# ----------------------------
# Load embeddings
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Load FAISS index
# ----------------------------
vectorstore = FAISS.load_local(
    "indian_law_index",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# ----------------------------
# Local LLM (Ollama)
# ----------------------------
llm = Ollama(
    model="llama3",
    temperature=0
)

# ----------------------------
# Request schema
# ----------------------------
class Query(BaseModel):
    question: str

# ----------------------------
# RAG Endpoint (MANUAL)
# ----------------------------
@app.post("/ask")
def ask(query: Query):
    # 1. Retrieve documents
    docs = retriever.invoke(query.question)

    # 2. Build context
    context = "\n\n".join(doc.page_content for doc in docs)

    # 3. Build prompt
    prompt = f"""
You are an expert Indian legal assistant.
Answer the question strictly using the context below.
If the answer is not present, say you do not know.

CONTEXT:
{context}

QUESTION:
{query.question}
"""

    # 4. Generate answer
    answer = llm.invoke(prompt)

    return {
        "question": query.question,
        "answer": answer,
        "sources": [doc.page_content[:200] + "..." for doc in docs]
    }
