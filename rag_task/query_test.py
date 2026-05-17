"""
Тестирует индекс несколькими запросами и показывает топ-3 чанка.
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
COLLECTION_NAME = "astral_conflict"
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"

TEST_QUERIES = [
    "Who is Xarn Velgor and what is his role?",
    "What is the Void Core and how was it destroyed?",
    "Tell me about the Synth Flux and the Veilkeepers",
    "Describe the homeworld Korrasis",
    "What ship does Joric Vane fly?",
    "Who is Grogen Bobs?",
    "Where is Buble Mountaint location?",
    "What is history of third space war?",
    "How long did the Grown Core last?",
]

print(f"Загружаем модель {EMBED_MODEL_NAME}...")
model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")

client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))
collection = client.get_collection(COLLECTION_NAME)

print(f"В коллекции: {collection.count()} чанков\n")
print("=" * 70)

for query in TEST_QUERIES:
    print(f"\n🔍 Запрос: {query}\n")

    q_emb = model.encode(["query: " + query], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=3)

    for i in range(len(results["ids"][0])):
        doc = results["documents"][0][i]
        meta = results["metadatas"][0][i]
        dist = results["distances"][0][i]
        snippet = doc[:250].replace("\n", " ") + ("..." if len(doc) > 250 else "")
        print(f"  [{i+1}] {meta['title']} (chunk {meta['chunk_id']}) | dist={dist:.3f}")
        print(f"      {snippet}\n")

    print("-" * 70)