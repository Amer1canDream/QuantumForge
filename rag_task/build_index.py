"""
Индексация для Intel Mac: маленькая модель, CPU, без MPS.
"""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import time
import glob
import torch
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

KB_DIR = "knowledge_base"
DB_DIR = "chroma_db"
COLLECTION_NAME = "astral_conflict"

EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200 
BATCH_SIZE = 16 
DEVICE = "cpu"  

print(f"Загружаем модель эмбеддингов: {EMBED_MODEL_NAME}")
t0 = time.time()
model = SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)
print(f"  ✓ за {time.time() - t0:.1f} с\n")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)

client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))
try:
    client.delete_collection(COLLECTION_NAME)
except Exception:
    pass

collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)

print("Режем документы на чанки...")
t0 = time.time()

all_chunks, all_metadatas, all_ids = [], [], []
files = sorted(glob.glob(os.path.join(KB_DIR, "*.txt")))

print(f"  Файлов найдено: {len(files)}")

for file_path in files:
    filename = os.path.basename(file_path)
    title = filename.replace(".txt", "").replace("_", " ")

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = splitter.split_text(text)

    for i, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        all_metadatas.append({
            "source": filename,
            "title": title,
            "chunk_id": i,
            "chunk_total": len(chunks),
        })
        all_ids.append(f"{filename}::chunk_{i}")

print(f"  ✓ {len(files)} документов → {len(all_chunks)} чанков "
      f"(за {time.time() - t0:.1f} с)\n")

if len(all_chunks) > 2000:
    print(f"⚠ ВНИМАНИЕ: {len(all_chunks)} чанков — это очень много.")
    print(f"   Проверь содержимое {KB_DIR}/ — возможно, там лишние файлы.")
    answer = input("   Продолжить? (y/n): ")
    if answer.lower() != "y":
        exit()

print("Считаем эмбеддинги (CPU, может занять несколько минут)...")
t0 = time.time()

prefixed_chunks = ["passage: " + c for c in all_chunks]

for start in range(0, len(prefixed_chunks), BATCH_SIZE):
    batch_texts = prefixed_chunks[start:start + BATCH_SIZE]
    batch_meta = all_metadatas[start:start + BATCH_SIZE]
    batch_ids = all_ids[start:start + BATCH_SIZE]
    batch_docs = all_chunks[start:start + BATCH_SIZE] 
    
    embeddings = model.encode(
        batch_texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).tolist()

    collection.add(
        ids=batch_ids,
        embeddings=embeddings,
        documents=batch_docs,
        metadatas=batch_meta,
    )

    done = min(start + BATCH_SIZE, len(prefixed_chunks))
    elapsed = time.time() - t0
    rate = done / elapsed if elapsed > 0 else 0
    print(f"  {done}/{len(prefixed_chunks)}  ({rate:.1f} чанков/с)")

elapsed = time.time() - t0
print(f"\n Индексация завершена за {elapsed:.1f} с")
print(f"  Размер коллекции: {collection.count()} чанков")
print(f"  БД сохранена в: {DB_DIR}/")