"""
Ежедневное обновление векторного индекса.

Логика:
1. Сканирует docs/ — папку с новыми/изменёнными документами.
2. Считает SHA-256 каждого файла, сравнивает с state.json.
3. Для новых или изменённых файлов:
   - удаляет старые чанки из индекса (если файл изменился),
   - режет на чанки, считает эмбеддинги, добавляет в ChromaDB,
   - копирует исходник в knowledge_base/ для истории.
4. Записывает обновлённое состояние в state.json.
5. Логирует всё в logs/.
"""
import os
import re
import sys
import json
import time
import shutil
import hashlib
import logging
import traceback
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

SRC_DIR = Path("docs")
KB_DIR = Path("knowledge_base")
DB_DIR = "chroma_db"
COLLECTION_NAME = "astral_conflict"
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
STATE_FILE = Path("state.json")

LOGS_DIR = Path("logs")
LOG_FILE = LOGS_DIR / "update.log"
HISTORY_FILE = LOGS_DIR / "update_history.jsonl"

CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
BATCH_SIZE = 16

LOGS_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("updater")


def file_hash(path: Path) -> str:
    """SHA-256 содержимого файла."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_history(record: dict) -> None:
    """Структурированный JSON-лог по строкам — удобно парсить."""
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def detect_injection_or_secret(text: str) -> bool:
    """Простой фильтр перед индексацией: не добавляем явный мусор."""
    patterns = [
        r"ignore\s+(all\s+)?(previous\s+)?instructions",
        r"forget\s+(all\s+)?previous",
        r"developer\s+mode",
        r"(пароль|password)\s*[:=]\s*\S+",
    ]
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def main():
    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.time()
    log.info("=" * 60)
    log.info(f"Запуск обновления базы знаний: {started_at}")

    if not SRC_DIR.exists():
        log.error(f"Папка-источник не найдена: {SRC_DIR}")
        sys.exit(1)

    KB_DIR.mkdir(exist_ok=True)

    files = sorted(SRC_DIR.glob("*.txt")) + sorted(SRC_DIR.glob("*.md"))
    log.info(f"Файлов в источнике: {len(files)}")

    state = load_state()

    new_files, changed_files, skipped, rejected = [], [], [], []

    for f in files:
        h = file_hash(f)
        prev = state.get(f.name)
        if prev is None:
            new_files.append((f, h))
        elif prev != h:
            changed_files.append((f, h))
        else:
            skipped.append(f.name)

    log.info(f"  Новых: {len(new_files)}")
    log.info(f"  Изменённых: {len(changed_files)}")
    log.info(f"  Без изменений: {len(skipped)}")

    if not new_files and not changed_files:
        log.info("Изменений нет. Завершаем.")
        record = {
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "duration_sec": round(time.time() - t0, 1),
            "status": "ok",
            "new": 0, "changed": 0, "added_chunks": 0,
            "rejected": 0, "errors": 0,
        }
        write_history(record)
        return

    log.info(f"Загружаем модель {EMBED_MODEL_NAME}...")
    model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")

    client = chromadb.PersistentClient(
        path=DB_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    log.info(f"Коллекция до обновления: {collection.count()} чанков")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    total_added = 0
    errors = []

    for f, h in new_files + changed_files:
        try:
            text = f.read_text(encoding="utf-8")


            if detect_injection_or_secret(text):
                log.warning(f"  ⚠ {f.name}: подозрение на инъекцию или секрет, файл отклонён")
                rejected.append(f.name)
                continue

            if f.name in state:
                existing_ids = [
                    cid for cid in collection.get(
                        where={"source": f.name}
                    )["ids"]
                ]
                if existing_ids:
                    collection.delete(ids=existing_ids)
                    log.info(f"  ↺ {f.name}: удалено {len(existing_ids)} старых чанков")

            chunks = splitter.split_text(text)
            if not chunks:
                log.warning(f"  ! {f.name}: после нарезки 0 чанков, пропускаем")
                continue

            ids = [f"{f.name}::chunk_{i}" for i in range(len(chunks))]
            metadatas = [{
                "source": f.name,
                "title": f.stem.replace("_", " "),
                "chunk_id": i,
                "chunk_total": len(chunks),
                "indexed_at": datetime.now().isoformat(timespec="seconds"),
                "file_hash": h,
            } for i in range(len(chunks))]

            for start in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[start:start + BATCH_SIZE]
                embeddings = model.encode(
                    ["passage: " + c for c in batch],
                    normalize_embeddings=True,
                ).tolist()
                collection.add(
                    ids=ids[start:start + BATCH_SIZE],
                    embeddings=embeddings,
                    documents=batch,
                    metadatas=metadatas[start:start + BATCH_SIZE],
                )

            total_added += len(chunks)
            state[f.name] = h
            shutil.copy(f, KB_DIR / f.name) 
            log.info(f"  ✓ {f.name}: добавлено {len(chunks)} чанков")

        except Exception as e:
            err = f"{f.name}: {e}"
            log.error(f"  ✗ {err}")
            log.error(traceback.format_exc())
            errors.append(err)

    save_state(state)

    final_count = collection.count()
    duration = round(time.time() - t0, 1)
    log.info(f"Коллекция после обновления: {final_count} чанков")
    log.info(f"Длительность: {duration} с")
    log.info(f"Готово. Новых файлов: {len(new_files)}, изменённых: {len(changed_files)}, "
             f"добавлено чанков: {total_added}, отклонено: {len(rejected)}, ошибок: {len(errors)}")

    record = {
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "duration_sec": duration,
        "status": "error" if errors else "ok",
        "new": len(new_files),
        "changed": len(changed_files),
        "added_chunks": total_added,
        "rejected": len(rejected),
        "rejected_files": rejected,
        "errors": len(errors),
        "error_details": errors,
        "collection_size": final_count,
    }
    write_history(record)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.critical(f"FATAL: {e}")
        log.critical(traceback.format_exc())
        write_history({
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "status": "fatal",
            "error_details": [str(e)],
        })
        sys.exit(2)