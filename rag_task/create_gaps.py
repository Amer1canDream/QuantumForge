
import json
import chromadb
from chromadb.config import Settings
from pathlib import Path

DB_DIR = "chroma_db"
COLLECTION_NAME = "astral_conflict"
BACKUP_FILE = Path("logs/gaps_backup.jsonl")
BACKUP_FILE.parent.mkdir(exist_ok=True)

GAPS = [
    {"source_contains": "Death_Star", "name": "Void Core (Death Star)"},
    {"source_contains": "Darth_Vader", "name": "Xarn Velgor (Darth Vader)"},
    {"source_contains": "The_Force", "name": "Synth Flux (The Force)"},
]

client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))
collection = client.get_collection(COLLECTION_NAME)
print(f"До удаления: {collection.count()} чанков")

with open(BACKUP_FILE, "w", encoding="utf-8") as backup:
    for gap in GAPS:
        all_data = collection.get(include=["documents", "metadatas"])
        ids_to_delete = []
        for cid, doc, meta in zip(all_data["ids"], all_data["documents"], all_data["metadatas"]):
            if gap["source_contains"] in meta.get("source", ""):
                ids_to_delete.append(cid)
                backup.write(json.dumps({
                    "id": cid, "document": doc, "metadata": meta
                }, ensure_ascii=False) + "\n")

        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
            print(f"  + Удалено {len(ids_to_delete)} чанков по теме '{gap['name']}'")
        else:
            print(f"  ! Чанков по '{gap['name']}' не найдено")

print(f"\nПосле удаления: {collection.count()} чанков")
print(f"Бэкап сохранён в {BACKUP_FILE} (для восстановления при необходимости)")