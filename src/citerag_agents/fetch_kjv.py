"""Download a public-domain KJV and write citerag's jsonl shape.

The text is not committed. citerag does not ship the full Bible (UK Crown
copyright on the Authorized Version). This writes data/kjv.jsonl, which is
gitignored. Source: scrollmapper/bible_databases formats/json/KJV.json
(66 books, 31,102 verses). Book codes match citerag's fixture (JHN, PSA, 1CO).
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from .config import FULL_CORPUS, REPO_ROOT

SOURCE_URL = "https://raw.githubusercontent.com/scrollmapper/bible_databases/master/formats/json/KJV.json"
EXPECTED_VERSES = 31102

# Protestant order, same codes citerag uses for the books that appear in its fixture.
CANON: list[tuple[str, str]] = [
    ("GEN", "Genesis"), ("EXO", "Exodus"), ("LEV", "Leviticus"), ("NUM", "Numbers"),
    ("DEU", "Deuteronomy"), ("JOS", "Joshua"), ("JDG", "Judges"), ("RUT", "Ruth"),
    ("1SA", "1 Samuel"), ("2SA", "2 Samuel"), ("1KI", "1 Kings"), ("2KI", "2 Kings"),
    ("1CH", "1 Chronicles"), ("2CH", "2 Chronicles"), ("EZR", "Ezra"), ("NEH", "Nehemiah"),
    ("EST", "Esther"), ("JOB", "Job"), ("PSA", "Psalms"), ("PRO", "Proverbs"),
    ("ECC", "Ecclesiastes"), ("SNG", "Song of Solomon"), ("ISA", "Isaiah"), ("JER", "Jeremiah"),
    ("LAM", "Lamentations"), ("EZK", "Ezekiel"), ("DAN", "Daniel"), ("HOS", "Hosea"),
    ("JOL", "Joel"), ("AMO", "Amos"), ("OBA", "Obadiah"), ("JON", "Jonah"),
    ("MIC", "Micah"), ("NAM", "Nahum"), ("HAB", "Habakkuk"), ("ZEP", "Zephaniah"),
    ("HAG", "Haggai"), ("ZEC", "Zechariah"), ("MAL", "Malachi"), ("MAT", "Matthew"),
    ("MRK", "Mark"), ("LUK", "Luke"), ("JHN", "John"), ("ACT", "Acts"), ("ROM", "Romans"),
    ("1CO", "1 Corinthians"), ("2CO", "2 Corinthians"), ("GAL", "Galatians"),
    ("EPH", "Ephesians"), ("PHP", "Philippians"), ("COL", "Colossians"),
    ("1TH", "1 Thessalonians"), ("2TH", "2 Thessalonians"), ("1TI", "1 Timothy"),
    ("2TI", "2 Timothy"), ("TIT", "Titus"), ("PHM", "Philemon"), ("HEB", "Hebrews"),
    ("JAS", "James"), ("1PE", "1 Peter"), ("2PE", "2 Peter"), ("1JN", "1 John"),
    ("2JN", "2 John"), ("3JN", "3 John"), ("JUD", "Jude"), ("REV", "Revelation"),
]


def convert(document: dict, dest: Path) -> int:
    books = document["books"]
    if len(books) != len(CANON):
        raise RuntimeError(f"Expected {len(CANON)} books, got {len(books)}.")
    if books[0]["name"] != "Genesis" or "Revelation" not in books[-1]["name"]:
        raise RuntimeError("This JSON is not the 66-book KJV in Protestant order.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with dest.open("w", encoding="utf-8") as handle:
        for order, ((code, display), book) in enumerate(zip(CANON, books, strict=True), start=1):
            for chapter in book["chapters"]:
                for verse in chapter["verses"]:
                    row = {
                        "book_ord": order,
                        "book": code,
                        "book_name": display,
                        "chapter": chapter["chapter"],
                        "verse": verse["verse"],
                        "text": verse["text"],
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
    if count != EXPECTED_VERSES:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Expected {EXPECTED_VERSES} verses, wrote {count}. The file was not kept.")
    return count


def fetch(dest: Path = FULL_CORPUS, url: str = SOURCE_URL) -> int:
    """Download and convert. Returns the verse count. Does not call OpenAI."""
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
        document = json.loads(response.read().decode("utf-8"))
    count = convert(document, dest)
    print(f"Wrote {count} verses to {dest.relative_to(REPO_ROOT)}")
    return count


def ensure_full_corpus() -> Path:
    if FULL_CORPUS.is_file():
        return FULL_CORPUS
    print(f"Full KJV jsonl not found at {FULL_CORPUS}. Downloading the public-domain source.")
    fetch(FULL_CORPUS)
    return FULL_CORPUS


def main() -> None:
    fetch()


if __name__ == "__main__":
    main()
