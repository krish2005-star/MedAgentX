"""Bounded deterministic linking of medical terms with explicit mention qualifiers."""

import re
from dataclasses import dataclass

from .store import TERM_KINDS, normalize

RULE_VERSION = "clinical-spans-v1"
SCOPED_BOUNDARY = re.compile(
    r"[.!?;\n]+|\b(?:but|however|whereas)\b|(?:\band\b|,)\s+(?=reports?\b|denies\b|has\b)", re.I
)
CLAUSE_BOUNDARY = re.compile(r"[.!?;\n]+|\b(?:but|however|whereas)\b", re.IGNORECASE)
QUALIFIERS = (
    ("negated", re.compile(r"\b(?:no|denies|denied|without|negative for|absence of|rules out)\b")),
    ("family_history", re.compile(r"\b(?:family history|mother|father|sister|brother)\b")),
    ("hypothetical", re.compile(r"\b(?:possible|possibly|suspected|suspect|consider|rule out|evaluate for|query|may have|if)\b")),
    ("historical", re.compile(r"\b(?:history of|prior|previous|remote|had in childhood)\b")),
    ("reported_present", re.compile(r"\b(?:reports|reported|presents with|has|observed|confirmed|demonstrates)\b")),
)
EXCLUDED_SEEDS = {"negated", "family_history", "historical"}


@dataclass(frozen=True)
class Mention:
    node_ids: tuple[str, ...]
    status: str
    origin: str
    method: str
    truncated: bool = False

    @property
    def ambiguous(self):
        return len(self.node_ids) > 1

    def metadata(self):
        return {"node_ids": list(self.node_ids), "status": self.status, "origin": self.origin,
                "method": self.method, "ambiguous": self.ambiguous}


def _status(words, start, origin):
    if origin == "task":
        return "task_hypothesis"
    prefix = " ".join(words[max(0, start - 7):start])
    for label, marker in QUALIFIERS:
        if marker.search(prefix):
            return label
    return "uncertain"


def link(store, case, tasks, node_types, *, phrase_words=6, aliases=True, synonyms=True, scoped=False):
    clauses = []
    for origin, text in (("case", case[:6000]), ("task", "\n".join(tasks)[:2000])):
        for clause in (SCOPED_BOUNDARY if scoped else CLAUSE_BOUNDARY).split(text):
            words = normalize(clause).split()
            if words:
                clauses.append((origin, words))
    phrases = {" ".join(words[start:end]) for _, words in clauses for start in range(len(words))
               for end in range(start + 1, min(len(words), start + phrase_words) + 1)}
    enabled_methods = [i for i, enabled in enumerate((True, aliases, synonyms)) if enabled]
    matches = store.terms(phrases, node_types, enabled_methods, **({"limit": 9} if scoped else {}))
    mentions = []
    for origin, words in clauses:
        start = 0
        while start < len(words):
            for end in range(min(len(words), start + phrase_words), start, -1):
                candidates = matches.get(" ".join(words[start:end]), [])
                if not candidates:
                    continue
                priority = candidates[0][2]
                node_ids = tuple(key for key, _, rank in candidates if rank == priority)
                mentions.append(Mention(node_ids, _status(words, start, origin), origin, TERM_KINDS[priority],
                                        truncated=scoped and len(node_ids) == 9))
                start = end
                break
            else:
                start += 1
    return list(dict.fromkeys(mentions))
