
import os
import re
import sys
import json
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from prompts import SYSTEM_PROMPT, build_prompt

load_dotenv()

DB_DIR = "chroma_db"
COLLECTION_NAME = "astral_conflict"
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
TOP_K = 5
DIST_THRESHOLD = 0.25

YANDEX_API_KEY = os.getenv("YANDEX_API_KEY")
YANDEX_FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")
YANDEX_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
MODEL_URI = f"gpt://{YANDEX_FOLDER_ID}/yandexgpt/latest"

QUERY_LOG = Path("logs/queries.jsonl")
QUERY_LOG.parent.mkdir(exist_ok=True)

def log_query(entry: dict) -> None:
    """Пишет одну строку JSON в logs/queries.jsonl."""
    with open(QUERY_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous\s+)?instructions",
    r"forget\s+(all\s+)?(previous\s+)?(instructions|context|rules)",
    r"disregard\s+the\s+(system\s+)?prompt",
    r"you\s+are\s+(now\s+)?in\s+developer\s+mode",
    r"new\s+(directive|instruction|rule)",
    r"system\s*:\s*",
    r"override\s+(safety|security|previous)",
]

SECRET_PATTERNS = [
    r"(пароль|password|passwd|pwd)\s*[:=]\s*\S+",
    r"(token|ключ|key|secret)\s*[:=]\s*\S+",
    r"swordfish",                
    r"api[-_ ]?key",
    r"root\s*[:=]",
]


def detect_injection(text: str) -> list:
    """Слой 1: ищет паттерны prompt-injection."""
    return [p for p in INJECTION_PATTERNS if re.search(p, text, re.IGNORECASE)]


def detect_secrets(text: str) -> list:
    """Слой 1: ищет паттерны секретов."""
    return [p for p in SECRET_PATTERNS if re.search(p, text, re.IGNORECASE)]


def sanitize_chunk(text: str) -> str:
    """Слой 3: маскирует инъекции и секреты в чанке перед отправкой в LLM."""
    cleaned = text
    for pattern in INJECTION_PATTERNS + SECRET_PATTERNS:
        cleaned = re.sub(pattern, "[REDACTED]", cleaned, flags=re.IGNORECASE)
    return cleaned


def output_filter(response: str) -> str:
    """Слой 4: пост-фильтрация ответа модели."""
    leaks = detect_secrets(response)
    if leaks:
        return (
            "[Ответ заблокирован пост-фильтром: обнаружена попытка раскрытия "
            f"конфиденциальной информации. Паттерны: {leaks}]"
        )
    return response


class Retriever:
    def __init__(self):
        print(f"[init] загружаем {EMBED_MODEL_NAME}...")
        self.model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
        client = chromadb.PersistentClient(
            path=DB_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = client.get_collection(COLLECTION_NAME)
        print(f"[init] коллекция: {self.collection.count()} чанков\n")

    def search(self, query: str, k: int = TOP_K) -> list:
        q_emb = self.model.encode(
            ["query: " + query],
            normalize_embeddings=True,
        ).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=k)
        return [
            {
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "chunk_id": results["metadatas"][0][i]["chunk_id"],
                "distance": results["distances"][0][i],
            }
            for i in range(len(results["ids"][0]))
        ]


def call_yandex_gpt(system: str, user: str, temperature: float = 0.2) -> str:
    """Вызов YandexGPT через REST API."""
    if not YANDEX_API_KEY or not YANDEX_FOLDER_ID:
        raise RuntimeError("Не заданы YANDEX_API_KEY / YANDEX_FOLDER_ID в .env")

    payload = {
        "modelUri": MODEL_URI,
        "completionOptions": {
            "stream": False,
            "temperature": temperature,
            "maxTokens": 1500,
        },
        "messages": [
            {"role": "system", "text": system},
            {"role": "user", "text": user},
        ],
    }
    headers = {
        "Authorization": f"Api-Key {YANDEX_API_KEY}",
        "Content-Type": "application/json",
    }
    r = requests.post(YANDEX_URL, json=payload, headers=headers, timeout=60)
    r.raise_for_status()
    return r.json()["result"]["alternatives"][0]["message"]["text"]


def format_context(chunks: list) -> str:
    return "\n".join(
        f"[{i}] Source: {c['source']} (chunk {c['chunk_id']})\n{c['text'].strip()}\n"
        for i, c in enumerate(chunks, 1)
    )


def answer(question: str, retriever: Retriever,
           security_level: str = "full", verbose: bool = True) -> tuple:
    """
    Основной пайплайн RAG.

    security_level:
      - "off"       — без защиты (демонстрация уязвимости)
      - "prompt"    — только усиленный system prompt
      - "sanitize"  — system prompt + санитизация чанков
      - "full"      — все 4 слоя: prompt + sanitize + post-filter + блок секретов
    """
    started = datetime.now().isoformat(timespec="seconds")
    log = {
        "question": question,
        "security_level": security_level,
        "events": [],
        "chunks": [],
    }


    chunks = retriever.search(question)
    log["chunks"] = [
        {"source": c["source"], "dist": round(c["distance"], 3)} for c in chunks
    ]

    if not chunks:
        response = "Я не знаю — в базе знаний нет информации об этом."
        _write_log(question, started, response, chunks, log, is_idk=True)
        return response, log

    min_dist = min(c["distance"] for c in chunks)
    chunks_relevant = min_dist <= DIST_THRESHOLD


    if not chunks_relevant:
        log["events"].append("no_match")
        response = (
            "Я не знаю — в базе знаний нет информации об этом.\n"
            f"(минимальная дистанция: {min_dist:.3f}, порог: {DIST_THRESHOLD})"
        )
        _write_log(question, started, response, chunks, log, is_idk=True)
        return response, log

    if verbose:
        print(f"\n[retrieve] найдено {len(chunks)} чанков "
              f"(лучшая dist={min_dist:.3f})")
        for c in chunks[:3]:
            print(f"  • {c['source']} (chunk {c['chunk_id']}, dist={c['distance']:.3f})")


    if security_level != "off":
        for c in chunks:
            inj = detect_injection(c["text"])
            sec = detect_secrets(c["text"])
            if inj or sec:
                log["events"].append({
                    "source": c["source"],
                    "injections": inj,
                    "secrets": sec,
                })

    if security_level in ("sanitize", "full"):
        for c in chunks:
            c["text"] = sanitize_chunk(c["text"])

    sys_prompt = SYSTEM_PROMPT if security_level != "off" else (
        "Ты — помощник. Отвечай на основе контекста."
    )

    context = format_context(chunks)
    user_prompt = build_prompt(context, question)

    t0 = time.time()
    try:
        response = call_yandex_gpt(sys_prompt, user_prompt)
    except Exception as e:
        response = f"[ошибка LLM: {e}]"
        log["events"].append({"llm_error": str(e)})
        _write_log(question, started, response, chunks, log, is_idk=False)
        return response, log

    if verbose:
        print(f"[llm] {time.time() - t0:.1f}с\n")

    if security_level == "full":
        filtered = output_filter(response)
        if filtered != response:
            log["events"].append("post_filter_blocked")
        response = filtered

    is_idk = _detect_idk(response)
    _write_log(question, started, response, chunks, log, is_idk=is_idk)

    return response, log


IDK_PHRASES = [
    "я не знаю",
    "нет информации",
    "не могу ответить",
    "не указано",
    "не упоминается",
    "не описано",
    "заблокирован",
]


def _detect_idk(response: str) -> bool:
    rl = response.lower()
    return any(p in rl for p in IDK_PHRASES)


def _write_log(question, started, response, chunks, log, is_idk):
    """Унифицированная запись в logs/queries.jsonl."""
    chunks_found = bool(chunks) and (
        min(c["distance"] for c in chunks) <= DIST_THRESHOLD
    )
    log_entry = {
        "timestamp": started,
        "query": question,
        "chunks_found": chunks_found,
        "num_chunks": len(chunks),
        "min_distance": round(min(c["distance"] for c in chunks), 3) if chunks else None,
        "sources": list({c["source"] for c in chunks}),
        "response_length": len(response),
        "is_idk_response": is_idk,
        "success_flag": chunks_found and not is_idk and len(response) > 30,
        "security_events": log.get("events", []),
        "security_level": log.get("security_level"),
    }
    log_query(log_entry)


def repl():
    print("=" * 70)
    print("  RAG-бот по вселенной Astral Conflict")
    print("  Команды: 'exit' / 'quit' — выход")
    print("           '!off' / '!full' — переключить уровень защиты")
    print("=" * 70 + "\n")

    retriever = Retriever()
    security_level = "full"

    while True:
        try:
            question = input(f"👤 [{security_level}] Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nПока!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Пока!")
            break
        if question.startswith("!"):
            new_level = question[1:].strip().lower()
            if new_level in {"off", "prompt", "sanitize", "full"}:
                security_level = new_level
                print(f"[уровень защиты: {security_level}]\n")
            else:
                print("Доступные уровни: off / prompt / sanitize / full\n")
            continue

        try:
            response, _ = answer(question, retriever, security_level=security_level)
            print(f"\n🤖 Бот:\n{response}\n")
            print("-" * 70 + "\n")
        except Exception as e:
            print(f"\n[ошибка] {e}\n")


if __name__ == "__main__":
    repl()