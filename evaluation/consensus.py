"""Offline preservation and validity checks for specialist synthesis artifacts."""

import json
from argparse import ArgumentParser
from pathlib import Path

from app.consensus.schemas import ConsensusOutput
from app.rag.corpus import read_json

ISSUE_KINDS = {"explicit_contradiction", "potential_disagreement", "risk_difference"}


def _contributions(output, kind=None):
    return {(item.id, item.text, contributor.specialist, contributor.original)
            for item in output.items if kind is None or item.kind == kind for contributor in item.contributions}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _coverage(expected, actual):
    return _ratio(len(expected & actual), len(expected))


def _scores(predicted, expected):
    return {"precision": _coverage(predicted, expected), "recall": _coverage(expected, predicted)}


def _references(output):
    references = {(ref.evidence_id, role) for ref in output.evidence for role in ref.specialists}
    sources = [part for item in output.items for part in item.contributions] + output.hypothesis_context
    if output.synthesis:
        sources.extend(output.synthesis.hypotheses)
    references.update((cite.evidence_id, cite.specialist) for source in sources for cite in source.evidence)
    return references


def evaluate(reference, output, *, labels=None, metadata=None):
    reference_findings = _contributions(reference, "finding")
    findings = _contributions(output, "finding")
    reference_hypotheses = _contributions(reference, "hypothesis")
    minority = {entry for entry in reference_hypotheses if entry[0] in reference.complementary_ids}
    roles = set(reference.successful_specialists)
    contributors = {part.specialist for item in output.items for part in item.contributions}
    proposed_references = _references(output)
    supplied_references = _references(reference)
    measures = {
        "finding_preservation": _coverage(reference_findings, findings),
        "unsupported_finding_count": len(findings - reference_findings),
        "missing_information_preservation": _coverage(_contributions(reference, "missing"),
                                                     _contributions(output, "missing")),
        "minority_hypothesis_preservation": _coverage(minority, _contributions(output, "hypothesis")),
        "high_risk_concern_preservation": _coverage(set(reference.safety_concerns.items()),
                                                   set(output.safety_concerns.items())),
        "specialist_attribution_validity": _coverage(contributors, roles),
        "invalid_attributed_item_count": len(_contributions(output) - _contributions(reference)),
        "evidence_identifier_validity": _coverage({identity for identity, _ in proposed_references},
                                                 {identity for identity, _ in supplied_references}),
        "evidence_attribution_validity": _coverage(proposed_references, supplied_references),
        "cross_role_duplicate_hypotheses_collapsed": (
            len(reference_hypotheses) - len({item.id for item in reference.items if item.kind == "hypothesis"})
        ),
        "debate_termination": output.debate_reason,
        "debate_rounds": max((turn.round for turn in output.debate), default=0),
    }
    if labels is not None:
        if not isinstance(labels.get("label"), str) or not labels["label"].strip():
            raise ValueError("Use an explicit label for the annotation set.")
        measures["judgment_label"] = labels["label"]
        for field, predicted in (
            ("agreement_ids", set(output.agreement_ids)),
            ("disagreement_ids", {issue.id for issue in output.issues if issue.kind in ISSUE_KINDS}),
        ):
            if field in labels:
                values = labels[field]
                if not isinstance(values, list) or not all(isinstance(value, str) and value.strip() for value in values):
                    raise ValueError("Annotated identifiers must be a list of strings.")
                measures[field] = _scores(predicted, set(values))
    telemetry = (metadata or {}).get("consensus", {})
    measures.update({key: telemetry.get(key) for key in ("additional_requests", "latency_seconds",
                                                         "debate_latency_seconds", "retry_attempts")})
    return measures


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Frozen deterministic ConsensusOutput over the same inputs.")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()

    def read(path):
        return read_json(path, 2_000_000) if path else None

    try:
        result = evaluate(ConsensusOutput.model_validate(read(args.reference)),
                          ConsensusOutput.model_validate(read(args.candidate)),
                          labels=read(args.labels), metadata=read(args.metadata))
    except (ValueError, OSError, AttributeError, TypeError):
        parser.error("Invalid consensus input, annotations or metadata.")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
