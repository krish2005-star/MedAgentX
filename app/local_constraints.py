"""Request-bound local wire contracts. Stable identifiers remain in trusted state."""
import json
from typing import Annotated, Literal, get_args

from pydantic import Field, create_model

from .consensus.local_wire import LocalSynthesis, select
from .critic.schemas import (Action, Answer, AnswerBatch, Comparison, EditBatch, Recheck, SemanticFinding, Verdict)
from .local_wire import CompactSpecialistOutput, Observation
from .schemas import AgentOutput, Nonblank

VERSION = "medagentx-local-reference-grammar-v5"


class ConstrainedOutput(AgentOutput):
    """Provider marker. Every subclass is rendered as a strict local grammar."""


def literal(values):
    return Literal[tuple(values)]


def links(values, maximum=16):
    if not values:
        return list[None], Field(max_length=0, strict=True)
    return list[literal(values)], Field(max_length=maximum, strict=True)


def required(name, **fields):
    return create_model(name, __base__=ConstrainedOutput, **fields)


def specialist_schema(role, evidence_ids):
    observation = create_model("ScopedObservation", __base__=Observation, refs=links(sorted(set(evidence_ids)), 3))
    return create_model("ScopedSpecialist", __base__=(CompactSpecialistOutput, ConstrainedOutput),
                        role=(literal([role]), ...),
                        possibilities=(list[observation], Field(max_length=4)),
                        findings=(list[observation], Field(max_length=6)))


def synthesis_schema(contexts, missing):
    rows = {}
    for i, row in enumerate(contexts):
        rows[f"h{i}"] = (required(
            f"Hypothesis{i}", f=links(range(len(row.finding_ids)), 20),
            m=links(range(len(row.missing_ids)), 20), e=links(range(len(row.evidence)), 20)), ...)
    return required("ScopedSynthesis", order=links(range(len(contexts)), 20),
                    rows=(required("HypothesisRows", **rows), ...),
                    missing=links(range(len(missing)), 20), abstain=(bool, ...))


def synthesize(reply, contexts, missing):
    items = reply.rows.model_dump()
    ranked = set(reply.order)
    for index, row in enumerate(items.values()):
        if index not in ranked and any(row.values()):
            raise ValueError("An unranked hypothesis cannot assert relationships.")
    compact = LocalSynthesis(
        priorities=[{"h": i, **items[f"h{i}"]} for i in reply.order], missing=reply.missing, abstain=reply.abstain,
    )
    return compact.canonical(contexts, missing)


def _short(limit):
    return Annotated[Nonblank, Field(max_length=limit)]


def answer_schema(questions, case_ids):
    return required("ScopedAnswers", **{
        f"q{i}": (required(f"Answer{i}", status=(Literal["answer", "unverified"], ...), note=(_short(180), ...),
                           e=links(range(len(q.evidence_ids))), x=links(range(len(case_ids)))), ...)
        for i, q in enumerate(questions)
    })


def answers(reply, questions, case_ids):
    batch = []
    for i, q in enumerate(questions):
        row = getattr(reply, f"q{i}")
        if row.status == "unverified":
            if row.e or row.x:
                raise ValueError("Unverified answers cannot claim references.")
            continue
        batch.append(Answer(question_id=q.id, summary=row.note,
                            evidence_ids=select(q.evidence_ids, row.e), case_statement_ids=select(case_ids, row.x)))
    return AnswerBatch(answers=batch)


def comparison_schema(questions, case_ids):
    return required("ScopedComparisons", **{
        f"c{i}": (required(f"Comparison{i}", v=(literal((*get_args(Verdict), "unverified")), ...),
                           why=(_short(240), ...), act=(literal((*get_args(Action), "unverified")), ...),
                           s=links(range(len(q.evidence_ids))), o=links(range(len(q.evidence_ids))),
                           x=links(range(len(case_ids))), limits=(list[_short(150)], Field(max_length=5))), ...)
        for i, q in enumerate(questions)
    })


def comparisons(reply, questions, case_ids):
    findings = []
    for i, q in enumerate(questions):
        row = getattr(reply, f"c{i}")
        if row.v == "unverified":
            if row.s or row.o or row.x or row.act != "unverified":
                raise ValueError("An unverified claim cannot select citations or a correction.")
            continue
        if row.act == "unverified":
            raise ValueError("A verified row requires an explicit disposition.")
        findings.append(SemanticFinding(
            claim_id=q.claim_id, verdict=row.v, rationale=row.why, action=row.act,
            supporting_evidence_ids=select(q.evidence_ids, row.s),
            contradictory_evidence_ids=select(q.evidence_ids, row.o),
            case_statement_ids=select(case_ids, row.x), limitations=row.limits))
    return Comparison(findings=findings)


def refinement_schema(offered):
    return required("ScopedRefinement", **{
        f"r{i}": (literal([*sorted(choices), "no_edit"]), ...) for i, choices in enumerate(offered.values())
    })


def refinements(reply, offered):
    return EditBatch(operations=[{"claim_id": key, "action": choice}
                                 for key, choice in zip(offered, reply.model_dump().values(), strict=True)
                                 if choice != "no_edit"])


def recheck_schema(offered):
    return required("ScopedRecheck", **{f"r{i}": (Literal["accept", "unverified"], ...) for i, _ in enumerate(offered)})


def rechecks(reply, offered):
    return Recheck(accepted_claim_ids=[key for key, status in zip(offered, reply.model_dump().values(), strict=True)
                                      if status == "accept"])


def grammar(schema):
    """Produce deterministic GBNF for the restricted required-key wire schema."""
    spec = schema.model_json_schema()
    definitions = spec.get("$defs", {})
    rules = []

    def quote(value):
        return json.dumps(json.dumps(value, ensure_ascii=True, separators=(",", ":")), ensure_ascii=True)

    def term(node):
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return term(definitions[name])
        if "const" in node:
            return quote(node["const"]) + " ws"
        if "enum" in node:
            return "( " + " | ".join(quote(value) for value in node["enum"]) + " ) ws"
        kind = node.get("type")
        if kind == "object":
            props = node.get("properties", {})
            if set(node.get("required", [])) != props.keys() or node.get("additionalProperties") is not False:
                raise ValueError("A constrained object must declare all keys as required.")
            fields = [f'{quote(name)} ws ":" ws {term(value)}' for name, value in props.items()]
            return '"{" ws ' + ' "," ws '.join(fields) + ' "}" ws'
        if kind == "array":
            lo, hi = node.get("minItems", 0), node["maxItems"]
            if hi == 0:
                return '"[" ws "]" ws'
            item = term(node["items"])
            tail = f'( "," ws {item} )'
            if hi > 1:
                tail += "{" + f"{max(lo-1, 0)},{hi-1}" + "}"
            else:
                tail = ""
            entries = f"( {item} {tail} )" + ("?" if lo == 0 else "")
            return f'"[" ws {entries} "]" ws'
        if kind == "string":
            return "string ws"
        if kind in ("boolean", "null"):
            return '( "true" | "false" ) ws' if kind == "boolean" else '"null" ws'
        raise ValueError(f"Unsupported constrained field type {kind}.")

    rules.append("root ::= ws " + term(spec))
    rules.append(r'ws ::= [ \t\n\r]*')
    rules.append(r'''string ::= "\"" char* "\""''')
    rules.append(r'''char ::= [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} )''')
    return "\n".join(rules) + "\n"
