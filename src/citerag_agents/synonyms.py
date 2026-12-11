"""Offline query expansion from modern wording to KJV wording.

BM25 only matches words that actually appear. A small map adds the KJV word
when the query uses a modern one. It is applied to every query. It does not
list questions or verse addresses.

The expanded terms are a second BM25 query, fused with the original by
reciprocal rank fusion (the same function citerag uses to merge rankings).
The original words stay in their own ranking, so a common synonym cannot
wash out a direct match.
"""

from __future__ import annotations

from citerag.index import tokenize

# Modern or common token -> extra KJV search terms.
# "careful" is the KJV word in "Be careful for nothing".
# "charity" is the KJV word for love in 1 Corinthians 13.
# "suffereth" / "longsuffering" are the KJV words for patient.
QUERY_EXPANSION: dict[str, tuple[str, ...]] = {
    "anxiety": ("careful",),
    "anxious": ("careful",),
    "worry": ("careful",),
    "worried": ("careful",),
    "patient": ("suffereth", "longsuffering"),
    "patience": ("suffereth", "longsuffering"),
    "love": ("charity",),
}


def expansion_terms(query: str) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    for token in tokenize(query):
        for extra in QUERY_EXPANSION.get(token, ()):
            if extra not in seen:
                seen.add(extra)
                terms.append(extra)
    return terms
