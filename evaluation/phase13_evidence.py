"""Prepare a narrow synthetic provider pilot evidence bundle for human review."""
import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.kg.store import COLUMNS, Dataset, GraphStore, build_graph
from app.live_evidence import VERSION, asset_hashes
from app.rag.corpus import DEFAULT_CORPUS, read_json

EDGE_IDS = ("kg-61ecb9a00d34179917b67f16", "kg-da4fdd0731836d09a966f11d")
TEXT_IDS = ("nhlbi-asthma-symptoms", "nhlbi-asthma-diagnosis", "nhlbi-heart-attack-symptoms",
            "nhlbi-coronary-symptoms", "ninds-tia", "ninds-stroke-signs",
            "niddk-gerd-symptoms", "niddk-gallstone-symptoms", "niddk-hypoglycemia")
ATTRIBUTION = ("PrimeKG release 2.1; original directed association and unaltered source labels; "
               "MONDO (CC BY 4.0), HPO (source terms and attribution), Harvard Dataverse deposit (CC0).")


def build(output, parent):
    with closing(GraphStore(parent)) as upstream, TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp)
        source = temp / "selected.csv"
        with source.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            for identifier in EDGE_IDS:
                edge = upstream.db.execute("SELECT relation,display,source,target FROM edges WHERE id=?",
                                           (identifier,)).fetchone()
                relation, display, *keys = edge
                row = {"relation": relation, "display_relation": display}
                for side, endpoint in zip(("x", "y"), keys, strict=True):
                    node = upstream.resolutions([endpoint])[0]
                    for field, key in (("index", "primekg_index"), ("id", "native_id"),
                                       ("type", "type"), ("name", "name"), ("source", "namespace")):
                        row[f"{side}_{field}"] = node[key]
                writer.writerow(row)
        bundle = temp / "bundle"
        bundle.mkdir()
        original = read_json(DEFAULT_CORPUS, 2_000_000)
        original["version"] = VERSION
        original["documents"] = [{**row, "external_processing": "requires_stage_approval"}
                                 for row in original["documents"] if row["id"] in TEXT_IDS]
        if len(original["documents"]) != len(TEXT_IDS):
            raise ValueError("Reviewed text inventory changed.")
        (bundle / "text.json").write_text(json.dumps(original, sort_keys=True, ensure_ascii=False) + "\n")
        graph = bundle / "graph.sqlite"
        build_graph(source, graph, Dataset("Restricted PrimeKG 2.1 pilot excerpt", VERSION,
                    "https://dataverse.harvard.edu/api/access/datafile/6180620", ATTRIBUTION, "actual"),
                    provenance={"source_sha256": upstream.manifest["artifact_sha256"],
                                "original_edge_ids": list(EDGE_IDS)})
        with closing(GraphStore(graph)) as store:
            edges = [row[0] for row in store.db.execute("SELECT id FROM edges ORDER BY id")]
        if edges != sorted(EDGE_IDS):
            raise ValueError("Directed graph edge inventory changed.")
        manifest = {"scope": VERSION, "provider": "gemini-developer-api", "purpose": "synthetic-research-only",
                    "text_ids": sorted(TEXT_IDS), "graph_edge_ids": edges,
                    "text_rights": "Project-authored factual summaries. Owner approval required for provider disclosure.",
                    "graph_rights": ATTRIBUTION,
                    "disposition": "Candidate only. Stage-specific rights and provider-use approvals required."}
        (bundle / "permissions.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if output.exists():
            raise FileExistsError(output)
        bundle.rename(output)
    return asset_hashes(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("parent", type=Path)
    args = cli.parse_args()
    print(json.dumps(build(args.destination, args.parent), indent=2))
