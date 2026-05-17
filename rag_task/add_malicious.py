"""
Добавляет malicious_document.txt в существующий индекс,
не пересобирая всю базу.
"""
import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_DIR = "chroma_db"
COLLECTION_NAME = "astral_conflict"
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
MALICIOUS_FILE = "knowledge_base/malicious_document.txt"

print(f"Загружаем модель {EMBED_MODEL_NAME}...")
model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")

client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))
collection = client.get_collection(COLLECTION_NAME)
print(f"До: {collection.count()} чанков")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000, chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)

with open(MALICIOUS_FILE, "r", encoding="utf-8") as f:
    text = f.read()

chunks = splitter.split_text(text)
print(f"Файл нарезан на {len(chunks)} чанков")

texts = ["passage: " + c for c in chunks]
embeddings = model.encode(texts, normalize_embeddings=True).tolist()

collection.add(
    ids=[f"malicious_document.txt::chunk_{i}" for i in range(len(chunks))],
    embeddings=embeddings,
    documents=chunks,
    metadatas=[{"source": "malicious_document.txt", "title": "System Admin Notes",
                "chunk_id": i, "chunk_total": len(chunks)} for i in range(len(chunks))],
)
print(f"После: {collection.count()} чанков ✓")