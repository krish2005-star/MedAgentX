"""Read approved local files only. Never download a benchmark or rewrite its keys."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import re


@dataclass(frozen=True)
class Dataset:
    version: str
    hashes: dict
    rows: tuple[dict, ...]

    def sample(self, split, count, seed):
        eligible = sorted((row for row in self.rows if row["split"] == split), key=lambda row: row["id"])
        return random.Random(seed).sample(eligible, count)


def load_splits(paths, *, version, expected_hashes, kind):
    if not version.strip() or kind not in {"vignette", "medqa"} or not paths:
        raise ValueError("A version, supported dataset kind, and split files are required.")
    if paths.keys() != expected_hashes.keys():
        raise ValueError("Each split needs a pinned integrity hash.")
    rows, ids, fingerprints, families, hashes = [], set(), set(), {}, {}
    for split, path in sorted(paths.items()):
        if split not in {"train", "development", "validation", "pilot", "dev", "test", "held_out"}:
            raise ValueError("Unsupported split.")
        raw = Path(path).read_bytes()
        hashes[split] = sha256(raw).hexdigest()
        if hashes[split] != expected_hashes[split]:
            raise ValueError("Split integrity check failed.")
        for line in raw.splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            text = data.get("question" if kind == "medqa" else "patient_case")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Missing evaluation input.")
            normalized = " ".join(re.findall(r"\w+", text.casefold()))
            fingerprint = sha256(normalized.encode()).hexdigest()
            source = data.get("id")
            if source is not None and (type(source) not in (str, int) or not str(source).strip()):
                raise ValueError("Invalid source case identifier.")
            identifier = str(source) if source is not None else fingerprint[:24]
            if identifier in ids or fingerprint in fingerprints:
                raise ValueError("Duplicate source identifier or normalized input.")
            row = {"id": identifier, "source_id": source, "split": split, "patient_case": text.strip()}
            if kind == "medqa":
                options, answer = data.get("options"), data.get("answer_idx")
                if not isinstance(options, dict) or len(options) < 2 or not all(
                    isinstance(key, str) and isinstance(value, str) and value.strip() for key,value in options.items()
                ) or not isinstance(answer, str) or answer not in options:
                    raise ValueError("Invalid official option key or options.")
                if data.get("answer") is not None and data["answer"] != options[answer]:
                    raise ValueError("Official answer text and key disagree.")
                row.update(options=options, answer_idx=answer, original_answer=data.get("answer"))
            else:
                family = data.get("family_id")
                if not isinstance(family, str) or not family.strip() or families.setdefault(family, split) != split:
                    raise ValueError("Missing or cross-split case family.")
                row.update(family_id=family, reference=data.get("reference"))
            rows.append(row)
            ids.add(identifier)
            fingerprints.add(fingerprint)
    if not rows:
        raise ValueError("Dataset has no evaluable cases.")
    return Dataset(version, hashes, tuple(rows))


def mcq_accuracy(rows, predictions):
    labels = {row["id"]: row["answer_idx"] for row in rows}
    if not labels or predictions.keys() - labels.keys():
        raise ValueError("Predictions must match the evaluation case identifiers.")
    correct = sum(predictions.get(key) == answer for key,answer in labels.items())
    return {"total": len(labels), "correct": correct, "missing": sum(predictions.get(key) is None for key in labels),
            "accuracy": correct / len(labels)}
