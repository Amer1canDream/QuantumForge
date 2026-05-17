import os
import re
import json

SRC_DIR = "source_docs"
DST_DIR = "knowledge_base"
MAP_FILE = "terms_map.json"

os.makedirs(DST_DIR, exist_ok=True)

with open(MAP_FILE, "r", encoding="utf-8") as f:
    terms_map = json.load(f)

sorted_terms = sorted(terms_map.items(), key=lambda x: -len(x[0]))


def replace_terms(text: str) -> str:
    for original, replacement in sorted_terms:
        pattern = re.compile(r"\b" + re.escape(original) + r"\b", re.IGNORECASE)
        text = pattern.sub(replacement, text)
    return text


def process_file(filename: str) -> None:
    src_path = os.path.join(SRC_DIR, filename)
    dst_path = os.path.join(DST_DIR, filename)

    with open(src_path, "r", encoding="utf-8") as f:
        text = f.read()

    new_text = replace_terms(text)

    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(new_text)

    print(f"✓ {filename}")


def verify(text: str) -> list:
    leaks = []
    for original in terms_map:
        if re.search(r"\b" + re.escape(original) + r"\b", text, re.IGNORECASE):
            leaks.append(original)
    return leaks


if __name__ == "__main__":
    files = [f for f in os.listdir(SRC_DIR) if f.endswith(".txt")]
    print(f"Обработка {len(files)} файлов...\n")

    for fname in files:
        process_file(fname)

    print("\n--- Проверка на утечки ---")
    total_leaks = 0
    for fname in os.listdir(DST_DIR):
        with open(os.path.join(DST_DIR, fname), "r", encoding="utf-8") as f:
            leaks = verify(f.read())
        if leaks:
            print(f"⚠ {fname}: {leaks}")
            total_leaks += len(leaks)

    if total_leaks == 0:
        print("✓ Утечек нет. База чистая.")
    else:
        print(f"⚠ Найдено {total_leaks} утечек — добавьте их в terms_map.json")