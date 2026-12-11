from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .config import DATA_DIR

FACTS_PATH = DATA_DIR / "facts.jsonl"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


def load_facts(path: Path | None = None) -> list[dict]:
    source = path or FACTS_PATH
    if not source.exists():
        return []

    facts: list[dict] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            fact = json.loads(line)
        except json.JSONDecodeError:
            continue
        fact["_line"] = line_number
        facts.append(fact)
    return facts


def list_verified_facts(path: Path | None = None) -> list[dict]:
    return [fact for fact in load_facts(path) if fact.get("verified") is True]


def answer_for(query: str, path: Path | None = None) -> dict | None:
    """Return one exact verified fact, or None so the model can answer normally."""
    normalized_query = normalize(query)
    if not normalized_query:
        return None

    for fact in list_verified_facts(path):
        aliases = fact.get("aliases", [])
        candidates = [fact.get("question", ""), *aliases]
        if normalized_query in {normalize(candidate) for candidate in candidates if candidate}:
            answer = str(fact.get("answer", "")).strip()
            if answer:
                return fact
    return None
