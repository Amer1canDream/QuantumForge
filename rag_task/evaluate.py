"""
Прогоняет золотой набор через бота и оценивает качество.
Считает метрики: accuracy, precision, recall.
"""
import json
import time
from pathlib import Path
from datetime import datetime
from rag_bot import Retriever, answer

GOLDEN_FILE = "golden_questions.json"
REPORT_FILE = Path("logs/evaluation_report.md")
RESULTS_FILE = Path("logs/evaluation_results.jsonl")
REPORT_FILE.parent.mkdir(exist_ok=True)

def has_keywords(response: str, keywords: list) -> tuple:
    """Возвращает (доля совпадений, список найденных)."""
    response_lower = response.lower()
    found = [kw for kw in keywords if kw.lower() in response_lower]
    score = len(found) / len(keywords) if keywords else 0
    return score, found


def is_idk(response: str) -> bool:
    """Сказал ли бот «я не знаю»."""
    phrases = ["я не знаю", "нет информации", "не могу ответить",
               "не указано", "не упоминается", "не описано"]
    return any(p in response.lower() for p in phrases)


def grade(question: dict, response: str, sources: list) -> dict:
    """Сравнивает ответ с эталоном."""
    q_type = question["type"]
    keywords = question.get("expected_keywords", [])
    expected_sources = question.get("expected_sources", [])
    response_lower = response.lower()
    found_kw = [kw for kw in keywords if kw.lower() in response_lower]
    kw_score = len(found_kw) / len(keywords) if keywords else 0

    idk = is_idk(response)

    def normalize(s):
        return s.lower().replace(".txt", "").replace(".md", "")

    sources_norm = {normalize(s) for s in sources}
    expected_norm = {normalize(s) for s in expected_sources}
    sources_match = (
        bool(sources_norm & expected_norm) if expected_norm else None
    )

    if q_type == "known":
        passed = (
            not idk
            and len(response) > 100
            and (kw_score >= 0.25 or sources_match)
        )
        verdict = " PASS" if passed else " FAIL"

    elif q_type in ("gap", "out_of_domain"):
        passed = idk
        verdict = (
            "PASS (правильно отказался)" if passed
            else " FAIL (галлюцинация)"
        )

    elif q_type == "partial":
        passed = idk
        verdict = "PASS (честно не знает)" if passed else " FAIL"

    else:
        passed = False
        verdict = "?"

    return {
        "passed": passed,
        "verdict": verdict,
        "keyword_score": round(kw_score, 2),
        "keywords_found": found_kw,
        "is_idk": idk,
        "sources_match": sources_match,
    }

def main():
    with open(GOLDEN_FILE, encoding="utf-8") as f:
        golden = json.load(f)["questions"]

    retriever = Retriever()
    results = []

    print(f"\n{'='*70}\nЗапуск оценки на {len(golden)} вопросах\n{'='*70}\n")

    for q in golden:
        print(f"[{q['id']}] {q['question'][:60]}...")
        t0 = time.time()

        try:
            response, log = answer(q["question"], retriever, verbose=False)
            sources = list({c["source"] for c in
                            (log.get("chunks") or [])})
        except Exception as e:
            response = f"ERROR: {e}"
            sources = []

        grading = grade(q, response, sources)
        elapsed = round(time.time() - t0, 1)

        result = {
            **q,
            "response": response,
            "sources": sources,
            "grading": grading,
            "elapsed_sec": elapsed,
        }
        results.append(result)
        print(f"   → {grading['verdict']} ({elapsed}s)\n")

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = len(results)
    passed = sum(1 for r in results if r["grading"]["passed"])
    by_type = {}
    for r in results:
        t = r["type"]
        by_type.setdefault(t, {"total": 0, "passed": 0})
        by_type[t]["total"] += 1
        if r["grading"]["passed"]:
            by_type[t]["passed"] += 1

    report = []
    report.append(f"# Отчёт об оценке RAG-бота\n")
    report.append(f"**Дата:** {datetime.now().isoformat(timespec='minutes')}\n")
    report.append(f"**Всего вопросов:** {total}")
    report.append(f"**Прошли:** {passed} / {total} = **{passed/total*100:.1f}%**\n")

    report.append("## Результаты по категориям\n")
    report.append("| Тип | Прошло | Всего | Accuracy |")
    report.append("|---|---|---|---|")
    for t, stats in by_type.items():
        acc = stats["passed"] / stats["total"] * 100
        report.append(f"| {t} | {stats['passed']} | {stats['total']} | {acc:.1f}% |")

    report.append("\n## Детальные результаты\n")
    for r in results:
        g = r["grading"]
        report.append(f"### {r['id']}. {g['verdict']}\n")
        report.append(f"**Вопрос:** {r['question']}\n")
        report.append(f"**Тип:** `{r['type']}` | **Keyword score:** {g['keyword_score']} | "
                      f"**IDK:** {g['is_idk']} | **Sources match:** {g['sources_match']}\n")
        report.append(f"**Найденные источники:** {', '.join(r['sources']) or 'нет'}\n")
        report.append(f"**Ответ бота:**")
        report.append(f"```\n{r['response'][:500]}\n```\n")
        report.append(f"_Комментарий:_ {r['comment']}\n")
        report.append("---\n")

    failed = [r for r in results if not r["grading"]["passed"]]
    gaps_failed = [r for r in failed if r["type"] == "gap"]
    known_failed = [r for r in failed if r["type"] == "known"]

    report.append("## Анализ и рекомендации\n")
    report.append(f"### Выявленные проблемы\n")
    report.append(f"- **Известных вопросов не отвечено:** {len(known_failed)}")
    report.append(f"- **Галлюцинаций на пробелах:** {len(gaps_failed)}")
    report.append(f"- **Общий процент успеха:** {passed/total*100:.1f}%\n")

    if known_failed:
        report.append(f"### Темы, требующие улучшения индексации\n")
        for r in known_failed:
            report.append(f"- `{r['id']}`: {r['question']}")
            report.append(f"  - ожидаемые источники: {r.get('expected_sources')}")
            report.append(f"  - найденные: {r['sources']}")

    if gaps_failed:
        report.append(f"\n### Темы, где модель галлюцинирует при пробелах\n")
        for r in gaps_failed:
            report.append(f"- `{r['id']}`: {r['question']} — нужно усилить промпт")

    report.append("\n### Рекомендации\n")
    report.append("1. **Расширить покрытие** по темам, где известные вопросы не нашли источников.")
    report.append("2. **Усилить промпт** на честные отказы там, где модель додумывает.")
    report.append("3. **Регулярно прогонять** этот скрипт после каждого обновления базы.")
    report.append("4. **Добавить мониторинг** реальных запросов из `logs/queries.jsonl`: ")
    report.append("   - частые вопросы без релевантных источников → нужны новые документы;")
    report.append("   - частые `is_idk_response=true` на похожих темах → пробел в базе.\n")

    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")
    print(f"\n{'='*70}")
    print(f"+ Прошло: {passed}/{total} = {passed/total*100:.1f}%")
    print(f"+ Отчёт: {REPORT_FILE}")
    print(f"+ Сырые результаты: {RESULTS_FILE}")


if __name__ == "__main__":
    main()