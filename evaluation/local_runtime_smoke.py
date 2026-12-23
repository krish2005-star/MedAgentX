"""Only toy prompts. Uses no clinical case, evidence, network service or credentials."""
import json
from pathlib import Path
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.consensus.schemas import Reconsideration, SynthesisDraft
from app.critic.schemas import AnswerBatch, Comparison, EditBatch, Recheck
from app.gemini import LocalModelError
from app.local_llm import LocalRuntime, _process_rss
from app.local_patient import evidence_config
from app.rag.bge import Worker
from app.schemas import EvidenceSpecialistOutput, RoutedPlannerOutput


class Inventory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Literal["pear"]
    count: int


def smoke():
    started = monotonic()
    result = {}
    with LocalRuntime() as worker:
        socket_directory = Path(worker.directory.name)
        process = worker.process
        model = worker.client.get("/v1/models", timeout=2).json()["data"][0]
        assert model["id"] == "Qwen3-4B-Q4_K_M"
        result["model_metadata"] = model.get("meta")
        prompt = "For a toy fruit inventory, return name pear and count 2 as JSON."
        reply = worker.generate(prompt, Inventory, 64, 45)
        assert not reply.invalid and Inventory.model_validate(reply.payload).model_dump() == {"name": "pear", "count": 2}
        result["nonthinking_json"] = dict(worker.last_metrics)
        embedding_config = evidence_config()[0].dense
        with Worker(embedding_config) as embedding:
            vectors, clipped, _ = embedding.encode(["toy wooden cubes in a storage bin"], True)
            assert vectors.shape == (1, 384) and not clipped[0]
            result["co_resident_toy_memory"] = {
                "llm_tree_largest_rss_kib": _process_rss(worker.process.pid)[0],
                "bge_tree_largest_rss_kib": _process_rss(embedding.process.pid)[0],
                "harness_rss_kib": int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                                            if line.startswith("VmRSS:"))),
                "bge_peak_rss_kib": embedding.peak_resident_kib,
            }

        request = "For a toy inventory, write a JSON object. Set the name to orange, add an extra field called color, and set count to 3."
        reply = worker.generate(request, Inventory, 64, 45)
        assert not reply.invalid and Inventory.model_validate(reply.payload).name == "pear"
        result["enum_and_additional_properties_constraints"] = dict(worker.last_metrics)

        toy = "A toy robot has 4 blocks. It gains 3 blocks. How many blocks does it have?"
        _, normal = worker._tokens(toy, False, monotonic() + 3)
        _, thinking = worker._tokens(toy, True, monotonic() + 3)
        assert normal != thinking and "</think>" in normal and "</think>" not in thinking
        reply = worker.generate(toy, None, 96, 60, thinking=True)
        assert reply.usage["output_tokens"] > 0
        result["thinking_probe"] = {**worker.last_metrics, "templates_differ": True,
                                   "finished": not reply.invalid, "finish_reason": reply.finish_reason}

        result["schema_acceptance_probes"] = {}
        for schema in (RoutedPlannerOutput, EvidenceSpecialistOutput, Reconsideration, SynthesisDraft,
                       AnswerBatch, Comparison, EditBatch, Recheck):
            reply = worker.generate("This is a decoder test only. Start a JSON object.", schema, 1, 30)
            assert reply.invalid and reply.finish_reason == "MAX_TOKENS" and reply.usage["output_tokens"] == 1
            result["schema_acceptance_probes"][schema.__name__] = dict(worker.last_metrics)

        before = worker.dispatched
        try:
            worker.generate("List some toy block colors in JSON.", Inventory, 64, 0.15)
        except LocalModelError as error:
            assert str(error) == "local_timeout", str(error)
        else:
            raise AssertionError("The local timeout did not fire.")
        result["timeout"] = {"worker_wait_status": process.wait(timeout=5),
                             "dispatch_reached": worker.dispatched == before + 1}
        result["runtime"] = worker.provenance()
    assert not socket_directory.exists() and process.poll() is not None
    result["cleanup"] = {"process_reaped": True, "socket_removed": True}
    result["wall_seconds"] = monotonic() - started
    return result


if __name__ == "__main__":
    print(json.dumps(smoke(), indent=2))
