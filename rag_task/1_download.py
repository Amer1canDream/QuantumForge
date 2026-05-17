import os
import re
import time
import requests
from bs4 import BeautifulSoup

BASE = "https://starwars.fandom.com/wiki/"
OUT_DIR = "source_docs"
os.makedirs(OUT_DIR, exist_ok=True)


PAGES = [
    "Darth_Vader", "Luke_Skywalker", "Leia_Organa", "Han_Solo",
    "Obi-Wan_Kenobi", "Yoda", "Sheev_Palpatine", "Anakin_Skywalker",
    "Padmé_Amidala", "Mace_Windu", "Qui-Gon_Jinn", "Darth_Maul",
    "Boba_Fett", "Chewbacca", "Lando_Calrissian", "Count_Dooku",
    "Death_Star", "Millennium_Falcon", "Star_Destroyer",
    "X-wing_starfighter", "TIE_Fighter", "Lightsaber",
    "Tatooine", "Coruscant", "Alderaan", "Naboo", "Hoth",
    "Endor", "Dagobah", "Mustafar",
    "The_Force", "Jedi", "Sith", "Galactic_Empire",
    "Rebel_Alliance", "Galactic_Republic", "Clone_Wars",
    "Wookiee", "Ewok", "Mandalorian",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (RAG-knowledge-base-builder)"}


def clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.select(
        "script, style, table, .infobox, .navbox, .reference, "
        ".mw-editsection, .toc, .gallery, .thumb, .mw-references-wrap, "
        "#References, #External_links, sup.reference"
    ):
        tag.decompose()

    content = soup.select_one("div.mw-parser-output")
    if not content:
        return ""

    paragraphs = []
    for p in content.find_all(["p", "h2", "h3"]):
        text = p.get_text(" ", strip=True)
        text = re.sub(r"\[\d+\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 30:
            paragraphs.append(text)

    return "\n\n".join(paragraphs)


def download_page(slug: str) -> None:
    url = BASE + slug
    print(f"-> {slug}")
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        text = clean_text(r.text)
        if not text:
            print(f"  ! пусто, пропускаю")
            return
        path = os.path.join(OUT_DIR, f"{slug}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {slug.replace('_', ' ')}\n\n{text}\n")
        print(f"  ✓ {len(text)} символов")
    except Exception as e:
        print(f"  ✗ ошибка: {e}")


if __name__ == "__main__":
    for slug in PAGES:
        download_page(slug)
        time.sleep(1)
    print(f"\nГотово. Файлов: {len(os.listdir(OUT_DIR))}")