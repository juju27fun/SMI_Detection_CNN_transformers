#!/usr/bin/env python3
"""Create an Anki .apkg package from the curated thesis revision CSV."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import genanki


BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "anki_thesis_revision_basic_manual_reversals.csv"
OUT_PATH = BASE / "anki_thesis_revision_basic_manual_reversals.apkg"

MODEL_ID = 170518202601


MODEL = genanki.Model(
    MODEL_ID,
    "P1 Thesis Defense Basic",
    fields=[
        {"name": "Front"},
        {"name": "Back"},
    ],
    templates=[
        {
            "name": "Card 1",
            "qfmt": "{{Front}}",
            "afmt": "{{FrontSide}}<hr id=\"answer\">{{Back}}",
        },
    ],
)


def stable_id(text: str, offset: int = 0) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    # genanki deck/model ids should be positive 31-bit-ish ints.
    return int(digest[:8], 16) + offset


def normalize_tags(raw: str) -> list[str]:
    tags = []
    for tag in raw.replace("/", "_").split():
        cleaned = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in tag)
        if cleaned:
            tags.append(cleaned)
    return tags


def main() -> None:
    decks: dict[str, genanki.Deck] = {}
    note_count = 0

    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            deck_name = row["Deck"]
            if deck_name not in decks:
                decks[deck_name] = genanki.Deck(stable_id(deck_name), deck_name)

            front = row["Front"]
            back = row["Back"]
            tags = normalize_tags(row.get("Tags", ""))
            if row.get("Difficulty"):
                tags.append(f"difficulty_{row['Difficulty']}")

            note = genanki.Note(
                model=MODEL,
                fields=[front, back],
                tags=tags,
                guid=genanki.guid_for(deck_name, front, back),
            )
            decks[deck_name].add_note(note)
            note_count += 1

    package = genanki.Package(list(decks.values()))
    package.write_to_file(OUT_PATH)

    print(f"Wrote {note_count} notes/cards to {OUT_PATH}")
    print(f"Decks: {len(decks)}")


if __name__ == "__main__":
    main()
