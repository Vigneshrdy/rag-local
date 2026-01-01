# index_documents.py

from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

print("Loading dataset...")
dataset = load_dataset("ShoaibSSM/IndianLawUnified", split="train")

docs = []
for row in dataset:
    text = f"""
Question:
{row['instruction']}

Answer:
{row['response']}
"""
    docs.append(Document(page_content=text.strip()))

print(f"Loaded {len(docs)} documents")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("indian_law_index")

print("FAISS index saved ✅")
