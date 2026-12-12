"""Loads the SHL catalog and does simple keyword search over it."""

import json
import math
import re
from collections import Counter
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "shl_product_catalog.json"

# Catalog "keys" -> single-letter test type codes (from CONTRACT.md)
TYPE_CODES = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

STOPWORDS = set(
    "a an and are as at be but by can do for from has have i in is it its me my of on or our "
    "so that the their them they this to us we what which who will with you your need want "
    "looking hiring hire role candidates candidate assessment assessments test tests".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9+#]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def test_type(item: dict) -> str:
    codes = [TYPE_CODES[k] for k in item.get("keys", []) if k in TYPE_CODES]
    return ", ".join(sorted(set(codes)))


class Catalog:
    def __init__(self, path: Path = CATALOG_PATH):
        with open(path, encoding="utf-8") as f:
            self.items: list[dict] = json.load(f)
        for i, item in enumerate(self.items):
            item["id"] = i
            item["test_type"] = test_type(item)
        self.urls = {item["link"] for item in self.items}

        # Simple BM25 index. Name words count 3x so "Java" finds Java tests first.
        self.docs = [
            tokenize(" ".join([it["name"]] * 3 + [it["description"], " ".join(it["keys"]), " ".join(it["job_levels"])]))
            for it in self.items
        ]
        self.doc_tf = [Counter(d) for d in self.docs]
        self.avg_len = sum(len(d) for d in self.docs) / len(self.docs)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query: str, k: int = 20) -> list[dict]:
        """Return the top-k items for a free-text query (BM25)."""
        terms = tokenize(query)
        if not terms:
            return []
        k1, b = 1.5, 0.75
        scores = []
        for i, tf in enumerate(self.doc_tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in terms:
                if t in tf:
                    s += self.idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / self.avg_len))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [self.items[i] for _, i in scores[:k]]

    def find_mentioned(self, text: str) -> list[dict]:
        """Items whose full name appears in the text (e.g. a shortlist we gave earlier)."""
        low = text.lower()
        found = [it for it in self.items if it["name"].lower() in low]
        # Drop names that only matched as part of a longer matched name ("SQL (New)" inside "MySQL (New)").
        names = [it["name"].lower() for it in found]
        found = [it for it in found if not any(it["name"].lower() != n and it["name"].lower() in n for n in names)]
        return sorted(found, key=lambda it: low.find(it["name"].lower()))  # keep the order they were listed in

    def get(self, item_id) -> dict | None:
        try:
            i = int(item_id)
        except (TypeError, ValueError):
            return None
        return self.items[i] if 0 <= i < len(self.items) else None

    def find_by_name(self, name: str) -> dict | None:
        name = name.strip().lower()
        for it in self.items:
            if it["name"].lower() == name:
                return it
        return None
