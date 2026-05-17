"""
Анализирует logs/queries.jsonl и ищет паттерны:
- частые запросы без ответа,
- источники, которые редко используются,
- средние метрики.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

LOG_FILE = Path("logs/queries.jsonl")

if not LOG_FILE.exists():
    print(f"Лог не найден: {LOG_FILE}")
    exit()

queries = []
with open(LOG_FILE, encoding="utf-8") as f:
    for line in f:
        queries.append(json.loads(line))

total = len(queries)
print(f"\nВсего запросов в логе: {total}")

if total == 0:
    exit()

# Метрики
idk_count = sum(1 for q in queries if q["is_idk_response"])
success = sum(1 for q in queries if q["success_flag"])
no_chunks = sum(1 for q in queries if not q["chunks_found"])

print(f"\n--- Общие метрики ---")
print(f"  Успешные ответы:     {success}/{total} ({success/total*100:.1f}%)")
print(f"  Ответы 'не знаю':    {idk_count}/{total} ({idk_count/total*100:.1f}%)")
print(f"  Без релевантных чанков: {no_chunks}/{total} ({no_chunks/total*100:.1f}%)")

# Топ источников
sources = Counter()
for q in queries:
    for s in q["sources"]:
        sources[s] += 1
print(f"\n--- Топ-10 источников ---")
for src, cnt in sources.most_common(10):
    print(f"  {cnt:>4}× {src}")

# Запросы, на которые часто не отвечает
unanswered = [q for q in queries if q["is_idk_response"] or not q["chunks_found"]]
print(f"\n--- Запросы без ответа ({len(unanswered)} шт.) ---")
for q in unanswered[:20]:
    print(f"  • {q['query']}")

# Средняя дистанция (показатель уверенности)
distances = [q["min_distance"] for q in queries if q["min_distance"] is not None]
if distances:
    avg_dist = sum(distances) / len(distances)
    print(f"\nСредняя min-distance: {avg_dist:.3f}")
    print("(Чем ниже — тем увереннее поиск находит релевантное)")