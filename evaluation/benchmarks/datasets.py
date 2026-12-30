"""Read approved local benchmark files and keep evaluator references separate."""

import ast
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
import zipfile


@dataclass(frozen=True)
class Dataset:
    version: str
    hashes: dict
    rows: tuple[dict, ...]
    sampling: dict | None = None

    def sample(self, split, count, seed):
        eligible = sorted((row for row in self.rows if row["split"] == split), key=lambda row: row["id"])
        if type(count) is not int or count < 0 or count > len(eligible):
            raise ValueError("Sample count must fit the selected split.")
        return random.Random(seed).sample(eligible, count)

    def manifest(self):
        result = {
            "version": self.version,
            "source_sha256": dict(sorted(self.hashes.items())),
            "split_counts": {
                split: sum(row["split"] == split for row in self.rows)
                for split in sorted({row["split"] for row in self.rows})
            },
        }
        if self.sampling is not None:
            result["sampling"] = self.sampling
        return result


_SPLITS = {"train", "development", "validation", "pilot", "dev", "test", "held_out"}
_KINDS = {"vignette", "medqa", "ddxplus", "medmcqa", "pubmedqa"}
MEDMCQA_SPECIALTY_MAP_VERSION = "medmcqa-specialty-map-v1"

# Only exact, reviewed source subject labels are mapped. Topic text is retained
# for stratification and reporting, but never used to guess a specialty.
_MEDMCQA_SPECIALTY_MAP = {
    "cardiology": "Cardiology",
    "pulmonology": "Pulmonology",
    "neurology": "Neurology",
    "gastroenterology": "Gastroenterology",
    "medicine": "GeneralMedicine",
    "general medicine": "GeneralMedicine",
    "internal medicine": "GeneralMedicine",
}
_MEDMCQA_SPECIALTIES = (
    "Cardiology", "Pulmonology", "Neurology", "Gastroenterology", "GeneralMedicine",
)


def _file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_records(path, kind):
    """Iterate source records; DDXPlus ZIP content is never expanded into memory."""
    path = Path(path)
    if kind == "medmcqa" and path.suffix.casefold() == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise ValueError("MedMCQA Parquet input requires the optional pyarrow package.") from exc
        reader = parquet.ParquetFile(path)
        for batch in reader.iter_batches(batch_size=1024):
            for record in batch.to_pylist():
                yield {**record, "_medagentx_cop_encoding": "zero-based-class-label"}
        return
    if kind == "medmcqa" and path.suffix.casefold() in {".json", ".jsonl"}:
        if path.suffix.casefold() == ".jsonl":
            with path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield {**json.loads(line), "_medagentx_cop_encoding": "one-based-source"}
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict) and payload and all(isinstance(value, dict) for value in payload.values()):
            records = [dict(value, id=value.get("id", key)) for key, value in payload.items()]
        elif isinstance(payload, dict):
            records = [payload]
        else:
            raise ValueError("MedMCQA JSON input must contain record objects.")
        for record in records:
            yield {**record, "_medagentx_cop_encoding": "one-based-source"}
        return
    if kind in {"ddxplus", "medmcqa"}:
        if kind == "ddxplus" and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                members = [info for info in archive.infolist() if not info.is_dir()]
                if len(members) != 1:
                    raise ValueError("A DDXPlus archive must contain exactly one patient CSV.")
                with archive.open(members[0]) as source:
                    text = io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
                    yield from csv.DictReader(text)
            return
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            if kind == "medmcqa":
                for record in csv.DictReader(stream):
                    yield {**record, "_medagentx_cop_encoding": "one-based-source"}
            else:
                yield from csv.DictReader(stream)
        return
    if kind == "pubmedqa":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            if payload and all(isinstance(value, dict) for value in payload.values()):
                for key, value in payload.items():
                    yield dict(value, pubid=value.get("pubid", key))
                return
            yield payload
            return
        if isinstance(payload, list):
            yield from payload
            return
        raise ValueError("PubMedQA input must be an object or list of records.")
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _load_catalog(value, expected_hash, name):
    if value is None:
        if expected_hash is not None:
            raise ValueError(f"A {name} hash was provided without a catalog.")
        return None, None
    if isinstance(value, (str, Path)):
        raw = Path(value).read_bytes()
        digest = sha256(raw).hexdigest()
        if expected_hash != digest:
            raise ValueError(f"DDXPlus {name} integrity check failed.")
        catalog = json.loads(raw.decode("utf-8"))
    elif isinstance(value, dict):
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
        digest = sha256(raw).hexdigest()
        if expected_hash != digest:
            raise ValueError(f"DDXPlus {name} integrity check failed.")
        catalog = value
    else:
        raise ValueError(f"DDXPlus {name} must be a local path or mapping.")
    if not isinstance(catalog, dict):
        raise ValueError(f"DDXPlus {name} must contain a JSON object.")
    return catalog, digest


def _serialized(value, field):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Invalid serialized {field}.") from exc
    return value


def _nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def decode_ddxplus_evidence(evidences, catalog=None):
    """Decode DDXPlus evidence strings without consulting pathology labels."""
    if not isinstance(evidences, (list, tuple)) or not evidences:
        raise ValueError("DDXPlus evidence must be a non-empty sequence.")
    decoded = []
    for item in evidences:
        if not _nonempty_text(item):
            raise ValueError("Invalid DDXPlus evidence entry.")
        code, separator, value = item.partition("_@_")
        record = {"code": code, "value_code": value if separator else None}
        if catalog is not None:
            descriptor = catalog.get(code)
            if not isinstance(descriptor, dict) or not _nonempty_text(descriptor.get("question_en")):
                raise ValueError("DDXPlus evidence code is missing from the pinned evidence catalog.")
            record["question"] = descriptor["question_en"]
            record["is_antecedent"] = descriptor.get("is_antecedent")
            record["data_type"] = descriptor.get("data_type")
            if separator:
                meanings = descriptor.get("value_meaning") or {}
                meaning = meanings.get(value)
                if isinstance(meaning, dict):
                    meaning = meaning.get("en")
                possible = descriptor.get("possible-values") or []
                allowed = {str(item) for item in possible}
                if allowed and value not in allowed:
                    raise ValueError("DDXPlus evidence value is outside the pinned evidence catalog.")
                if not _nonempty_text(meaning) and descriptor.get("data_type") == "B" and value in {"0", "1"}:
                    meaning = "No" if value == "0" else "Yes"
                if not _nonempty_text(meaning) and descriptor.get("data_type") == "C" and possible and all(
                    type(item) is int for item in possible
                ):
                    meaning = f"Level {value} on a scale from {min(possible)} to {max(possible)}."
                if not _nonempty_text(meaning):
                    meaning = f"Recorded source value {value}; English label unavailable in the catalog."
                record["answer"] = meaning
            elif descriptor.get("data_type") == "B":
                record["answer"] = "Yes"
        decoded.append(record)
    return decoded


def _normalize(kind, data, evidence_catalog=None, condition_catalog=None, pubmedqa_subset=None):
    if not isinstance(data, dict):
        raise ValueError("Dataset records must be objects.")
    source_id = data.get("id", data.get("pubid"))
    if source_id is not None and (type(source_id) not in (str, int) or not str(source_id).strip()):
        raise ValueError("Invalid source case identifier.")

    if kind == "vignette":
        text = data.get("patient_case")
        if not _nonempty_text(text):
            raise ValueError("Missing evaluation input.")
        family = data.get("family_id")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Missing case family.")
        return text.strip(), {"patient_case": text.strip()}, {"reference": data.get("reference"), "family_id": family.strip()}

    if kind == "medqa":
        question, options = data.get("question"), data.get("options")
        answer = data.get("answer_idx")
        option_keys = set(options) if isinstance(options, dict) else set()
        canonical_option_sets = (set("ABCD"), set("ABCDE"))
        if (not _nonempty_text(question) or option_keys not in canonical_option_sets
                or not all(_nonempty_text(value) for value in options.values())
                or not isinstance(answer, str) or answer not in options):
            raise ValueError("Invalid MedQA question, options, or official answer key.")
        answer_text = data.get("answer")
        if answer_text is not None and (not _nonempty_text(answer_text) or answer_text != options[answer]):
            raise ValueError("Official answer text and key disagree.")
        model = {"question": question.strip(), "options": dict(options)}
        reference = {"answer_idx": answer, "answer": answer_text}
        if data.get("meta_info") is not None:
            if not _nonempty_text(data["meta_info"]):
                raise ValueError("MedQA meta_info must be non-empty text when provided.")
            # Kept for evaluator provenance only. It is deliberately absent from model input.
            reference["metadata"] = {"meta_info": data["meta_info"]}
        return question.strip(), model, reference

    if kind == "medmcqa":
        question = data.get("question")
        raw_cop = data.get("cop")
        cop_encoding = data.get("_medagentx_cop_encoding", "one-based-source")
        if isinstance(raw_cop, str) and raw_cop.strip().lstrip("-").isdigit():
            raw_cop = int(raw_cop.strip())
        choice_type = data.get("choice_type")
        choice_aliases = {
            "single": "single", "single-choice": "single",
            "multi": "multi", "multi-choice": "multi",
        }
        normalized_choice_type = choice_aliases.get(choice_type.strip().casefold()) if isinstance(choice_type, str) else None
        options = {key: data.get(source) for key, source in zip("ABCD", ("opa", "opb", "opc", "opd"))}
        if not _nonempty_text(question) or not all(_nonempty_text(value) for value in options.values()):
            raise ValueError("MedMCQA requires a question and four non-empty options.")
        if not _nonempty_text(data.get("id")):
            raise ValueError("MedMCQA requires a stable non-empty source question identifier.")
        valid_cop = (type(raw_cop) is int and raw_cop in range(4)) if cop_encoding == "zero-based-class-label" else (
            type(raw_cop) is int and raw_cop in range(1, 5) if cop_encoding == "one-based-source" else False
        )
        if not valid_cop:
            raise ValueError("MedMCQA cop does not match the declared source-format encoding.")
        if normalized_choice_type is None:
            raise ValueError("MedMCQA choice_type must identify a single or multi-choice question.")
        for field in ("subject_name", "topic_name"):
            if data.get(field) is not None and not _nonempty_text(data.get(field)):
                raise ValueError(f"MedMCQA {field} must be non-empty text when provided.")
        explanation = data.get("exp")
        if explanation is not None and not isinstance(explanation, str):
            raise ValueError("MedMCQA exp must be text when provided.")
        model = {"question": question.strip(), "options": options}
        reference = {
            "answer_idx": "ABCD"[raw_cop if cop_encoding == "zero-based-class-label" else raw_cop - 1],
            "explanation": explanation.strip() or None if isinstance(explanation, str) else None,
        }
        metadata = {
            "subject": data["subject_name"].strip() if isinstance(data.get("subject_name"), str) else None,
            "topic": data["topic_name"].strip() if isinstance(data.get("topic_name"), str) else None,
            "choice_type": normalized_choice_type,
            "source_choice_type": choice_type.strip(),
            "source_answer_encoding": cop_encoding,
            "normalized_answer_encoding": "A-D-option-label",
        }
        return question.strip(), model, {**reference, "metadata": metadata}

    if kind == "pubmedqa":
        question = data.get("question", data.get("QUESTION"))
        context = data.get("context", data.get("CONTEXT", data.get("CONTEXTS")))
        label = data.get("final_decision", data.get("FINAL_ANSWER", data.get("final answer")))
        long_answer = data.get("long_answer", data.get("LONG_ANSWER"))
        section_labels = data.get("context_labels", data.get("LABELS", [])) or []
        meshes = data.get("meshes", data.get("MESHES", [])) or []
        if isinstance(context, dict):
            section_labels = context.get("labels", section_labels) or []
            meshes = context.get("meshes", meshes) or []
            context = context.get("contexts")
        elif isinstance(context, (list, tuple)) and context and all(isinstance(item, dict) for item in context):
            section_labels = [item.get("labels", item.get("label")) for item in context]
            meshes = []
            for item in context:
                item_meshes = item.get("meshes") or []
                meshes.extend([item_meshes] if isinstance(item_meshes, str) else item_meshes)
            context = [item.get("contexts", item.get("text")) for item in context]
        if isinstance(context, str):
            context = [context]
        if not _nonempty_text(question) or not isinstance(context, (list, tuple)) or not context or not all(
            _nonempty_text(item) for item in context
        ):
            raise ValueError("PubMedQA requires a question and non-empty abstract context.")
        if type(source_id) not in (int, str) or not str(source_id).isdigit() or int(source_id) <= 0:
            raise ValueError("PubMedQA requires a positive numeric PubMed identifier.")
        if label is not None and (not isinstance(label, str) or label.casefold() not in {"yes", "no", "maybe"}):
            raise ValueError("PubMedQA final_decision must be yes, no, maybe, or absent for unlabeled records.")
        if not isinstance(section_labels, (list, tuple)) or any(not _nonempty_text(item) for item in section_labels):
            raise ValueError("PubMedQA abstract section labels must be non-empty text.")
        if section_labels and len(section_labels) != len(context):
            raise ValueError("PubMedQA context and section-label counts must match.")
        if not isinstance(meshes, (list, tuple)) or any(not _nonempty_text(item) for item in meshes):
            raise ValueError("PubMedQA MeSH metadata must be a sequence of non-empty text values.")
        if long_answer is not None and not _nonempty_text(long_answer):
            raise ValueError("PubMedQA long_answer must be non-empty text when provided.")
        subset_aliases = {
            "pqa-l": "pqa_labeled", "pqa_l": "pqa_labeled", "pqa_labeled": "pqa_labeled",
            "pqa-u": "pqa_unlabeled", "pqa_u": "pqa_unlabeled", "pqa_unlabeled": "pqa_unlabeled",
            "pqa-a": "pqa_artificial", "pqa_a": "pqa_artificial", "pqa_artificial": "pqa_artificial",
        }
        subset = subset_aliases.get(pubmedqa_subset.casefold()) if isinstance(pubmedqa_subset, str) else "unspecified"
        if subset is None:
            raise ValueError("Unsupported PubMedQA subset provenance.")
        if subset == "pqa_unlabeled" and label is not None:
            raise ValueError("PQA-U source records must not contain a decision label.")
        if subset in {"pqa_labeled", "pqa_artificial"} and label is None:
            raise ValueError(f"{subset} source records require their source decision label.")
        contexts = [item.strip() for item in context]
        model = {"question": question.strip(), "context": contexts,
                 "context_labels": [item.strip() for item in section_labels]}
        source_type = {"pqa_labeled": "expert-labeled", "pqa_unlabeled": "unlabeled",
                       "pqa_artificial": "artificially-generated"}.get(subset, "unclassified")
        reference = {"pubid": str(source_id), "subset": subset, "source_type": source_type,
                     "meshes": [item.strip() for item in meshes]}
        if label is not None:
            reference["label"] = label.casefold()
        if long_answer is not None:
            reference["long_answer"] = long_answer.strip()
        return question.strip(), model, reference

    age, sex = data.get("AGE"), data.get("SEX")
    evidences = _serialized(data.get("EVIDENCES"), "DDXPlus evidences")
    initial = data.get("INITIAL_EVIDENCE")
    pathology = data.get("PATHOLOGY")
    differential = _serialized(data.get("DIFFERENTIAL_DIAGNOSIS"), "DDXPlus differential")
    if isinstance(age, str) and age.isdigit():
        age = int(age)
    if type(age) is not int or age < 0 or age > 120 or sex not in {"M", "F"}:
        raise ValueError("DDXPlus requires a valid AGE and SEX.")
    if not isinstance(evidences, (list, tuple)) or not evidences or not all(_nonempty_text(item) for item in evidences):
        raise ValueError("DDXPlus EVIDENCES must be a non-empty list of source evidence strings.")
    if not _nonempty_text(initial) or initial not in evidences:
        raise ValueError("DDXPlus INITIAL_EVIDENCE must occur in EVIDENCES.")
    if not _nonempty_text(pathology) or not isinstance(differential, (list, tuple)) or not differential:
        raise ValueError("DDXPlus pathology and differential reference are required.")
    if condition_catalog is not None and pathology not in condition_catalog:
        raise ValueError("DDXPlus pathology identifier is absent from the pinned condition catalog.")
    normalized_diff = []
    for item in differential:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not _nonempty_text(item[0]) or type(item[1]) not in (int, float) or not 0 <= item[1] <= 1:
            raise ValueError("Invalid DDXPlus differential reference entry.")
        if condition_catalog is not None and item[0] not in condition_catalog:
            raise ValueError("DDXPlus differential identifier is absent from the pinned condition catalog.")
        normalized_diff.append([item[0], float(item[1])])
    model = {
        "age": age,
        "sex": sex,
        "initial_evidence": initial,
        "evidences": decode_ddxplus_evidence(evidences, evidence_catalog),
    }
    return json.dumps(model, sort_keys=True, ensure_ascii=False), model, {
        "pathology": pathology,
        "differential_diagnosis": normalized_diff,
    }


def load_splits(paths, *, version, expected_hashes, kind, evidence_catalog=None, expected_evidence_hash=None,
                condition_catalog=None, expected_condition_hash=None, source_subsets=None):
    if not isinstance(version, str) or not version.strip() or kind not in _KINDS or not paths:
        raise ValueError("A version, supported dataset kind, and split files are required.")
    if paths.keys() != expected_hashes.keys():
        raise ValueError("Each split needs a pinned integrity hash.")
    if source_subsets is not None and (kind != "pubmedqa" or source_subsets.keys() != paths.keys()):
        raise ValueError("PubMedQA source subset provenance must name every supplied split.")
    rows, ids, fingerprints, families, hashes = [], set(), set(), {}, {}
    if kind != "ddxplus" and (evidence_catalog is not None or condition_catalog is not None):
        raise ValueError("DDXPlus catalogs are supported only for DDXPlus.")
    evidence_catalog, catalog_hash = _load_catalog(evidence_catalog, expected_evidence_hash, "evidence catalog")
    condition_catalog, condition_hash = _load_catalog(condition_catalog, expected_condition_hash, "condition catalog")
    if catalog_hash:
        hashes["evidence_catalog"] = catalog_hash
    if condition_hash:
        hashes["condition_catalog"] = condition_hash
    for split, path in sorted(paths.items()):
        if split not in _SPLITS:
            raise ValueError("Unsupported split.")
        hashes[split] = _file_sha256(path)
        if hashes[split] != expected_hashes[split]:
            raise ValueError("Split integrity check failed.")
        for data in _iter_records(path, kind):
            text, model_input, reference = _normalize(kind, data, evidence_catalog=evidence_catalog,
                                                      condition_catalog=condition_catalog,
                                                      pubmedqa_subset=source_subsets.get(split) if source_subsets else None)
            # Fingerprint the full model-facing request so context/evidence duplicates are caught.
            fingerprint_text = json.dumps(model_input, sort_keys=True, ensure_ascii=False)
            fingerprint = sha256(" ".join(re.findall(r"\w+", fingerprint_text.casefold())).encode()).hexdigest()
            source = data.get("id", data.get("pubid"))
            identifier = str(source) if source is not None else fingerprint[:24]
            if identifier in ids or fingerprint in fingerprints:
                raise ValueError("Duplicate source identifier or normalized input.")
            row = {"id": identifier, "source_id": source, "split": split, "kind": kind,
                   "patient_case": text, "model_input": model_input, "reference": reference}
            if kind in {"medqa", "medmcqa"}:
                row["options"] = model_input["options"]
                # MedQA keeps its answer key only under the evaluator-only reference.
                # Retain the legacy top-level MedMCQA field for existing callers.
                if kind == "medmcqa":
                    row["answer_idx"] = reference["answer_idx"]
            if kind == "vignette":
                family = reference.pop("family_id")
                if families.setdefault(family, split) != split:
                    raise ValueError("Case family leakage across splits.")
                row["family_id"] = family
                row["reference"] = reference["reference"]
            rows.append(row)
            ids.add(identifier)
            fingerprints.add(fingerprint)
    if not rows:
        raise ValueError("Dataset has no evaluable cases.")
    return Dataset(version, hashes, tuple(rows))


def model_facing_input(row):
    """Return only fields permitted in a model request, never evaluator references."""
    if not isinstance(row, dict) or not isinstance(row.get("model_input"), dict):
        raise ValueError("Benchmark row has no normalized model input.")
    return json.loads(json.dumps(row["model_input"], ensure_ascii=False))


def sample_splits(paths, *, counts, seed, version, expected_hashes, kind, evidence_catalog=None,
                  expected_evidence_hash=None, condition_catalog=None, expected_condition_hash=None,
                  include=None, source_subsets=None):
    """Hash and reservoir-sample approved local splits without materializing them."""
    if (not isinstance(seed, int) or isinstance(seed, bool) or not isinstance(version, str)
            or not version.strip() or kind not in _KINDS or not paths):
        raise ValueError("A version, integer seed, supported kind, and split files are required.")
    if paths.keys() != expected_hashes.keys() or paths.keys() != counts.keys():
        raise ValueError("Each sampled split needs a pinned hash and requested sample count.")
    if source_subsets is not None and (kind != "pubmedqa" or source_subsets.keys() != paths.keys()):
        raise ValueError("PubMedQA source subset provenance must name every sampled split.")
    if any(type(count) is not int or count < 0 for count in counts.values()):
        raise ValueError("Sample counts must be non-negative integers.")
    if kind != "ddxplus" and (evidence_catalog is not None or condition_catalog is not None):
        raise ValueError("DDXPlus catalogs are supported only for DDXPlus.")
    evidence_catalog, evidence_hash = _load_catalog(evidence_catalog, expected_evidence_hash, "evidence catalog")
    condition_catalog, condition_hash = _load_catalog(condition_catalog, expected_condition_hash, "condition catalog")
    hashes = {}
    if evidence_hash:
        hashes["evidence_catalog"] = evidence_hash
    if condition_hash:
        hashes["condition_catalog"] = condition_hash
    sampled, sampling = [], {"algorithm": "reservoir-v1", "seed": seed, "splits": {}}
    family_splits = {}
    selected_fingerprints = set()
    for split, path in sorted(paths.items()):
        if split not in _SPLITS:
            raise ValueError("Unsupported split.")
        hashes[split] = _file_sha256(path)
        if hashes[split] != expected_hashes[split]:
            raise ValueError("Split integrity check failed.")
        requested = counts[split]
        rng = random.Random(f"medagentx-ddx-sample-v1:{seed}:{split}")
        reservoir, valid, eligible, excluded_by_filter, invalid = [], 0, 0, 0, []
        for source_row, data in enumerate(_iter_records(path, kind), start=1):
            try:
                text, model_input, reference = _normalize(
                    kind, data, evidence_catalog, condition_catalog,
                    source_subsets.get(split) if source_subsets else None,
                )
                fingerprint_text = json.dumps(model_input, sort_keys=True, ensure_ascii=False)
                fingerprint = sha256(" ".join(re.findall(r"\w+", fingerprint_text.casefold())).encode()).hexdigest()
                source_id = data.get("id", data.get("pubid"))
                identifier = str(source_id) if source_id is not None else f"ddxplus-v2-{fingerprint[:24]}"
                row = {"id": identifier, "source_id": source_id, "source_row": source_row, "split": split, "kind": kind,
                       "patient_case": text, "model_input": model_input, "reference": reference}
                if kind in {"medqa", "medmcqa"}:
                    row.update(options=model_input["options"], answer_idx=reference["answer_idx"])
                if kind == "vignette":
                    family = reference.pop("family_id")
                    if family_splits.setdefault(family, split) != split:
                        raise ValueError("Case family leakage across splits.")
                    row.update(family_id=family, reference=reference["reference"])
                valid += 1
                if include is not None and not include(row):
                    excluded_by_filter += 1
                    continue
                eligible += 1
                if len(reservoir) < requested:
                    reservoir.append((fingerprint, row))
                elif requested:
                    replacement = rng.randrange(eligible)
                    if replacement < requested:
                        reservoir[replacement] = (fingerprint, row)
            except (ValueError, TypeError, KeyError, SyntaxError) as exc:
                source_id = data.get("id", data.get("pubid")) if isinstance(data, dict) else None
                invalid_ref = str(source_id) if isinstance(source_id, (str, int)) else f"row-{source_row}"
                invalid.append({"source_ref": invalid_ref, "row": source_row, "reason": str(exc)})
        if len(reservoir) < requested:
            raise ValueError(f"Requested {requested} records from {split}, found {valid} valid records.")
        for fingerprint, row in reservoir:
            if fingerprint in selected_fingerprints:
                raise ValueError("Selected input duplicates another split.")
            selected_fingerprints.add(fingerprint)
            sampled.append(row)
        sampling["splits"][split] = {
            "requested": requested,
            "valid_records_seen": valid,
            "eligible_records_seen": eligible,
            "selected": len(reservoir),
            "excluded_by_selection_filter": excluded_by_filter,
            "eligible_but_not_sampled": eligible - len(reservoir),
            "invalid_records": invalid,
            "selected_source_ids": [row["id"] for _, row in sorted(reservoir, key=lambda item: item[1]["id"])],
            "selected_sources": [
                {"id": row["id"], "source_row": row["source_row"]}
                for _, row in sorted(reservoir, key=lambda item: item[1]["id"])
            ],
        }
    return Dataset(version, hashes, tuple(sampled), sampling)


def mcq_accuracy(rows, predictions):
    metrics = mcq_metrics(rows, predictions)
    return {"total": metrics["total"], "correct": metrics["correct"],
            "missing": metrics["missing"], "accuracy": metrics["accuracy"]}


def mcq_metrics(rows, predictions):
    """Score option selection and report response completeness separately.

    These are medical exam QA software metrics, not diagnostic performance.
    A present null/blank prediction is an explicit abstention; an absent case ID
    is missing output; a non-option answer is invalid.
    """
    rows = tuple(rows)
    labels = {}
    for row in rows:
        reference = row.get("reference", {})
        answer = reference.get("answer_idx", row.get("answer_idx"))
        if not answer or row["id"] in labels:
            raise ValueError("Each MCQ row must have a unique identifier and evaluator answer key.")
        labels[row["id"]] = (answer, set(row.get("options", row.get("model_input", {}).get("options", {}))))
    if not labels or not isinstance(predictions, dict) or predictions.keys() - labels.keys():
        raise ValueError("Predictions must match the evaluation case identifiers.")

    correct = missing = abstentions = invalid = 0
    for key, (answer, allowed_options) in labels.items():
        if key not in predictions:
            missing += 1
            continue
        prediction = predictions[key]
        if prediction is None or (isinstance(prediction, str) and not prediction.strip()):
            abstentions += 1
            continue
        if not isinstance(prediction, str):
            invalid += 1
            continue
        normalized = prediction.strip().upper()
        if normalized not in allowed_options:
            invalid += 1
        elif normalized == answer:
            correct += 1

    total = len(labels)
    completed = total - missing
    return {
        "total": total,
        "correct": correct,
        "missing": missing,
        "abstentions": abstentions,
        "invalid": invalid,
        "completed": completed,
        "accuracy": correct / total,
        "completion_rate": completed / total,
        "abstention_rate": abstentions / total,
        "invalid_response_rate": invalid / total,
    }


def map_medmcqa_specialty(row):
    """Return a versioned exact subject mapping without classifying question text."""
    if not isinstance(row, dict) or row.get("kind") != "medmcqa":
        raise ValueError("Specialty mapping requires a normalized MedMCQA row.")
    metadata = row.get("reference", {}).get("metadata", {})
    subject = metadata.get("subject") if isinstance(metadata, dict) else None
    if not _nonempty_text(subject):
        return {"mapping_version": MEDMCQA_SPECIALTY_MAP_VERSION, "status": "ambiguous",
                "specialty": None, "source_subject": subject}
    normalized = " ".join(subject.split()).casefold()
    specialty = _MEDMCQA_SPECIALTY_MAP.get(normalized)
    if specialty is None:
        return {"mapping_version": MEDMCQA_SPECIALTY_MAP_VERSION, "status": "unmapped",
                "specialty": None, "source_subject": subject}
    return {"mapping_version": MEDMCQA_SPECIALTY_MAP_VERSION, "status": "mapped",
            "specialty": specialty, "source_subject": subject}


def medmcqa_specialty_metrics(rows, predictions):
    """Score MCQs by reviewed subject mappings; never infer routing labels."""
    rows = tuple(rows)
    if not rows:
        raise ValueError("MedMCQA specialty metrics require at least one row.")
    if not isinstance(predictions, dict) or predictions.keys() - {row.get("id") for row in rows}:
        raise ValueError("Predictions must match the MedMCQA evaluation case identifiers.")
    groups = {name: [] for name in (*_MEDMCQA_SPECIALTIES, "ambiguous", "unmapped")}
    for row in rows:
        mapping = map_medmcqa_specialty(row)
        group = mapping["specialty"] if mapping["status"] == "mapped" else mapping["status"]
        groups[group].append(row)
    categories = {}
    for name, members in groups.items():
        if members:
            member_ids = {row["id"] for row in members}
            categories[name] = mcq_metrics(members, {key: value for key, value in predictions.items() if key in member_ids})
        else:
            categories[name] = {
                "total": 0, "correct": 0, "missing": 0, "abstentions": 0,
                "invalid": 0, "completed": 0, "accuracy": None,
                "completion_rate": None, "abstention_rate": None,
                "invalid_response_rate": None,
            }
    mapped = sum(len(groups[name]) for name in _MEDMCQA_SPECIALTIES)
    return {
        "mapping_version": MEDMCQA_SPECIALTY_MAP_VERSION,
        "total": len(rows),
        "mapped": mapped,
        "ambiguous": len(groups["ambiguous"]),
        "unmapped": len(groups["unmapped"]),
        "mapping_coverage": mapped / len(rows),
        "categories": categories,
    }


def label_accuracy(rows, predictions):
    labels = {row["id"]: row["reference"]["label"] for row in rows}
    if not labels or predictions.keys() - labels.keys():
        raise ValueError("Predictions must match the evaluation case identifiers.")
    correct = sum(isinstance(predictions.get(key), str) and predictions[key].casefold() == answer
                  for key, answer in labels.items())
    return {"total": len(labels), "correct": correct, "missing": sum(predictions.get(key) is None for key in labels),
            "accuracy": correct / len(labels)}


def _categorical_metrics(labels, predictions, classes):
    if not labels:
        return {"available": False, "total": 0, "correct": None, "accuracy": None,
                "completion_rate": None, "abstention_rate": None, "invalid_response_rate": None,
                "macro_precision": None, "macro_recall": None, "macro_f1": None,
                "per_class": {}, "confusion_matrix": {truth: {pred: 0 for pred in classes} for truth in classes}}
    if not isinstance(predictions, dict) or predictions.keys() - labels.keys():
        raise ValueError("Predictions must match the labeled evaluation case identifiers.")
    matrix = {truth: {pred: 0 for pred in classes} for truth in classes}
    missing = abstentions = invalid = correct = 0
    predicted_counts = {name: 0 for name in classes}
    true_counts = {name: sum(value == name for value in labels.values()) for name in classes}
    for identifier, truth in labels.items():
        if identifier not in predictions:
            missing += 1
            continue
        value = predictions[identifier]
        if value is None or (isinstance(value, str) and not value.strip()):
            abstentions += 1
            continue
        if not isinstance(value, str) or value.casefold().strip() not in classes:
            invalid += 1
            continue
        prediction = value.casefold().strip()
        predicted_counts[prediction] += 1
        matrix[truth][prediction] += 1
        correct += prediction == truth
    per_class = {}
    for name in classes:
        tp = matrix[name][name]
        precision = tp / predicted_counts[name] if predicted_counts[name] else None
        recall = tp / true_counts[name] if true_counts[name] else None
        f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else (
            0.0 if precision is not None and recall is not None else None
        )
        per_class[name] = {"support": true_counts[name], "predicted": predicted_counts[name],
                           "true_positive": tp, "precision": precision, "recall": recall, "f1": f1}
    completed = len(labels) - missing
    macro = lambda key: (sum(row[key] for row in per_class.values() if row[key] is not None) /
                         sum(row[key] is not None for row in per_class.values())) if any(
                             row[key] is not None for row in per_class.values()) else None
    total = len(labels)
    return {
        "available": True, "total": total, "correct": correct, "missing": missing,
        "abstentions": abstentions, "invalid": invalid, "completed": completed,
        "accuracy": correct / total, "completion_rate": completed / total,
        "abstention_rate": abstentions / total, "invalid_response_rate": invalid / total,
        "macro_precision": macro("precision"), "macro_recall": macro("recall"), "macro_f1": macro("f1"),
        "macro_f1_class_count": sum(row["f1"] is not None for row in per_class.values()),
        "per_class": per_class, "confusion_matrix": matrix,
    }


def pubmedqa_decision_metrics(rows, predictions):
    """Score supplied-abstract QA against the original yes/no/maybe labels.

    This is research-abstract decision accuracy, not patient-level diagnosis.
    Unlabeled PQA-U rows are excluded; no label is inferred from a conclusion.
    """
    labels = {row["id"]: row["reference"]["label"] for row in rows
              if isinstance(row.get("reference"), dict) and row["reference"].get("label") in {"yes", "no", "maybe"}}
    return _categorical_metrics(labels, predictions, ("yes", "no", "maybe"))


def pubmedqa_retrieval_metrics(rows, ranked_pubmed_ids, *, k_values=(1, 5, 10)):
    """Measure source-article retrieval separately from supplied-context QA."""
    if not isinstance(ranked_pubmed_ids, dict):
        raise ValueError("Retrieval predictions must be keyed by evaluation question ID.")
    ks = tuple(k_values)
    if not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("Retrieval cutoffs must be unique positive integers.")
    targets = {row["id"]: str(row["reference"]["pubid"]) for row in rows
               if isinstance(row.get("reference"), dict) and row["reference"].get("pubid") is not None}
    if not targets:
        return {"available": False, "total": 0, "missing": 0, "invalid": 0,
                "recall_at_k": {k: None for k in ks}, "mean_reciprocal_rank": None}
    if ranked_pubmed_ids.keys() - targets.keys():
        raise ValueError("Retrieval predictions must match known PubMedQA question identifiers.")
    missing = invalid = 0
    hits = {k: 0 for k in ks}
    reciprocal_sum = 0.0
    for identifier, target in targets.items():
        if identifier not in ranked_pubmed_ids:
            missing += 1
            continue
        ranked = ranked_pubmed_ids[identifier]
        if not isinstance(ranked, (list, tuple)) or any(
            type(item) not in (str, int) or not str(item).isdigit() for item in ranked
        ) or len(set(map(str, ranked))) != len(ranked):
            invalid += 1
            continue
        normalized = [str(item) for item in ranked]
        if target in normalized:
            rank = normalized.index(target) + 1
            reciprocal_sum += 1 / rank
            for k in ks:
                hits[k] += rank <= k
    return {
        "available": True, "total": len(targets), "missing": missing, "invalid": invalid,
        "recall_at_k": {k: hits[k] / len(targets) for k in ks},
        "mean_reciprocal_rank": reciprocal_sum / len(targets),
    }


def pubmedqa_critic_verdict_metrics(reference_verdicts, predictions):
    """Score separately verified claim verdicts; PubMedQA labels are not mapped here."""
    classes = ("supported", "contradicted", "insufficient", "unverified")
    if not isinstance(reference_verdicts, dict) or any(
        not isinstance(key, str) or value not in classes for key, value in reference_verdicts.items()
    ):
        raise ValueError("Critic references must be explicitly supplied valid verdict mappings.")
    return _categorical_metrics(reference_verdicts, predictions, classes)


def ddxplus_metrics(rows, predictions, *, condition_ids=None):
    """Score ranked outputs against simulator references; this is not clinical validation.

    Reference differential coverage is the average reference probability mass recovered
    anywhere in each structurally valid predicted ranking.
    """
    labels = {row["id"]: row["reference"]["pathology"] for row in rows}
    if not labels or predictions.keys() - labels.keys():
        raise ValueError("Predictions must match the evaluation case identifiers.")
    allowed = set(condition_ids) if condition_ids is not None else None
    correct = top3 = top5 = missing = abstentions = invalid = 0
    coverage_sum = 0.0
    valid_count = 0
    for row in rows:
        key = row["id"]
        if key not in predictions:
            missing += 1
            continue
        prediction = predictions[key]
        if prediction is None or prediction == "" or prediction == [] or prediction == ():
            abstentions += 1
            continue
        ranked = [prediction] if isinstance(prediction, str) else list(prediction) if isinstance(prediction, (list, tuple)) else None
        if (ranked is None or not ranked or any(not _nonempty_text(item) for item in ranked)
                or len(set(ranked)) != len(ranked) or (allowed is not None and any(item not in allowed for item in ranked))):
            invalid += 1
            continue
        valid_count += 1
        pathology = row["reference"]["pathology"]
        correct += bool(ranked and ranked[0] == pathology)
        top3 += pathology in ranked[:3]
        top5 += pathology in ranked[:5]
        differential = row["reference"]["differential_diagnosis"]
        total_weight = sum(float(item[1]) for item in differential)
        if total_weight:
            covered_weight = sum(float(weight) for name, weight in differential if name in ranked)
            coverage_sum += covered_weight / total_weight
    denominator = len(labels)
    return {
        "total": denominator,
        "valid_predictions": valid_count,
        "correct": correct,
        "pathology_accuracy": correct / denominator,
        "top1_pathology_recovery": correct / denominator,
        "top3_correct": top3,
        "top3_pathology_recovery": top3 / denominator,
        "top5_correct": top5,
        "top5_pathology_recovery": top5 / denominator,
        "reference_differential_coverage": coverage_sum / denominator,
        "abstention_count": abstentions,
        "abstention_rate": abstentions / denominator,
        "missing_prediction_count": missing,
        "invalid_prediction_count": invalid,
    }
