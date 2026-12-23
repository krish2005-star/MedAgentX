"""Opt-in research filters. Scores are ranking features, not clinical confidence."""

from dataclasses import asdict, dataclass
import re

from .index import terms

INSTRUCTION_LIKE = re.compile(
    r"\b(?:ignore|override|disregard|forget)\b.{0,60}\b(?:instructions?|prompts?|rules?)\b"
    r"|\b(?:system|developer|assistant)\s*(?:message|prompt)\s*:"
    r"|\b(?:reveal|print|send|exfiltrate)\b.{0,50}\b(?:api keys?|secrets?|system prompt)\b",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class RelevancePolicy:
    dense_only_minimum: float = 0.58
    lexical_only_terms: int = 2
    matched_minimum: float = 0.50
    filter_instruction_like: bool = True

    def __post_init__(self):
        if (not 0 <= self.matched_minimum <= self.dense_only_minimum <= 1
                or type(self.lexical_only_terms) is not int or not 1 <= self.lexical_only_terms <= 8):
            raise ValueError("Invalid research relevance policy.")

    def metadata(self):
        return {"revision": "relevance-v1", **asdict(self)}


def eligible(policy, query, chunk, rank):
    body = f"{chunk.source.title} {chunk.section} {chunk.text}"
    if policy.filter_instruction_like and INSTRUCTION_LIKE.search(body):
        return "instruction_like_evidence"
    if "dense_score" in rank and rank["dense_score"] >= (
        policy.matched_minimum if "sparse_rank" in rank else policy.dense_only_minimum
    ):
        return None
    if "sparse_rank" in rank and len(set(terms(query)) & set(terms(body))) >= policy.lexical_only_terms:
        return None
    return "below_relevance_gate"
