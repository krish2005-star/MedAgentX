import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from uuid import UUID

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .config import Settings
from .consensus.schemas import MODES as CONSENSUS_MODES
from .consensus.schemas import ConsensusConfig
from .consensus.workflow import consensus_agent
from .critic.schemas import MODES as CRITIC_MODES
from .critic.schemas import CriticConfig
from .critic.workflow import critic_agent
from .gemini import ERROR_MESSAGES, Invoker
from .kg.context import GraphConfig
from .planner import planner_agent
from .rag.context import RetrievalConfig
from .rag.corpus import DEFAULT_CORPUS
from .rag.index import MODES, IndexConfig
from .registry import SPECIALIST_REGISTRY
from .report.workflow import report_agent
from .refinement import (consensus_reassessment_agent, critic_reverification_agent,
                         specialist_reassessment_agent)
from .schemas import DEFAULT_SPECIALIST_RESPONSE_CONTRACT, EvidenceSpecialistOutput
from .specialists.cardiology import cardiology_agent
from .specialists.gastroenterology import gastroenterology_agent
from .specialists.general_medicine import general_medicine_agent
from .specialists.neurology import neurology_agent
from .specialists.pulmonology import pulmonology_agent
from .state import PlannerState, RunContext, initial_state, workflow_status

builder = StateGraph(PlannerState, context_schema=RunContext)
nodes = (
    planner_agent, pulmonology_agent, cardiology_agent, neurology_agent,
    gastroenterology_agent, general_medicine_agent, consensus_agent, critic_agent,
    specialist_reassessment_agent, consensus_reassessment_agent, critic_reverification_agent, report_agent,
)
previous = START
for node in nodes:
    builder.add_node(node)
    builder.add_edge(previous, node.__name__)
    previous = node.__name__
builder.add_edge(previous, END)
graph = builder.compile()


def run_planner(
    patient_case: str,
    *,
    settings: Settings | None = None,
    invoker: Invoker | None = None,
    execution_id: UUID | None = None,
    retrieval: RetrievalConfig | None = None,
    knowledge_graph: GraphConfig | None = None,
    consensus: ConsensusConfig | None = None,
    case_id: str | None = None,
    critic: CriticConfig | None = None,
    report: bool = False,
    guarded_provider: bool = False,
    require_cardiology: bool = False,
    live_evidence=None,
    local_provider: bool = False,
    optimize_local: bool = False,
    compact_local: bool = False,
    specialist_response_contract: str = DEFAULT_SPECIALIST_RESPONSE_CONTRACT,
    consensus_profile: str = "deterministic-v1",
    max_model_invocations: int | None = None,
    reserved_model_invocations: int = 0,
    critic_profile: str = "default-v1",
    refinement_profile: str = "disabled",
) -> PlannerState:
    run = RunContext(settings, invoker, execution_id, retrieval, knowledge_graph, consensus, case_id, critic, report,
                     strict_responses=guarded_provider, guarded_provider=guarded_provider,
                     require_cardiology=require_cardiology, live_evidence=live_evidence, local_provider=local_provider,
                     optimize_local=optimize_local, compact_local=compact_local,
                     specialist_response_contract=specialist_response_contract,
                     consensus_profile=consensus_profile, max_model_invocations=max_model_invocations,
                     reserved_model_invocations=reserved_model_invocations, critic_profile=critic_profile,
                     refinement_profile=refinement_profile)
    try:
        with tracing_context(enabled=False):
            result = graph.invoke(initial_state(patient_case), context=run)
    finally:
        run.close()
    plan = result["planner_output"]
    deadline_message = ERROR_MESSAGES["deadline"]
    upstream_deadline = any(stage["reason"] == "deadline" for name, stage in run.stages.items()
                            if name == "planner" or name in SPECIALIST_REGISTRY)
    if upstream_deadline and not any(
        error.endswith(deadline_message) for error in result["errors"]
    ):
        result["errors"].append(deadline_message)
    result["metadata"] = run.metadata(workflow_status(result), plan)
    if run.refinement_profile != "disabled":
        result["metadata"]["refinement"] = result.get("refinement_outcome", {
            "status": "not_recorded", "cycle": 0, "target_specialists": [],
            "successful_specialists": [], "failed_specialists": [], "trigger_claim_ids": [],
        })
    return result


def load_sample_cases() -> list[dict]:
    data_path = Path(__file__).resolve().parents[1] / "data" / "sample_cases.json"
    with data_path.open(encoding="utf-8") as file:
        return json.load(file)


def main(retrieval: RetrievalConfig | None = None, knowledge_graph: GraphConfig | None = None,
         consensus: ConsensusConfig | None = None, critic: CriticConfig | None = None) -> int:
    enabled = {}
    if retrieval is not None:
        enabled["retrieval"] = retrieval
    if knowledge_graph is not None:
        enabled["knowledge_graph"] = knowledge_graph
    if consensus is not None and consensus.mode != "disabled":
        enabled["consensus"] = consensus
    if critic is not None and critic.mode != "disabled":
        enabled["critic"] = critic
    failed = False
    for case in load_sample_cases():
        print(f"\nTEST CASE: {case['id']} ({case['type']})")
        if "consensus" in enabled or "critic" in enabled:
            enabled["case_id"] = case["id"]
        result = run_planner(case["patient_case"], **enabled)
        plan = result["planner_output"]
        if plan is not None:
            print(f"Summary: {plan.case_summary}")
            print(f"Complexity: {plan.complexity}")
            print(f"Specialists: {plan.selected_specialists}")
            print(f"Tasks: {plan.reasoning_tasks}")
            print(f"Rationale: {plan.routing_rationale}")
            print(f"Multi-specialist: {plan.requires_multi_specialist}")

        for specialist, output in result["specialist_outputs"].items():
            print(f"\n--- {specialist} Assessment ---")
            print(f"Assessment: {output.assessment}")
            print(f"Risk Level: {output.risk_level}")
            print(f"Possible Conditions: {output.possible_conditions}")
            print(f"Supporting Findings: {output.supporting_findings}")
            print(f"Missing Information: {output.missing_information}")
            print(f"Rationale: {output.rationale}")
            print(f"Limitations: {output.limitations}")
            if isinstance(output, EvidenceSpecialistOutput):
                for claim in output.evidence_supported_conditions + output.evidence_supported_findings:
                    print(f"Evidence-linked statement: {claim.statement} [{', '.join(claim.evidence_ids)}]")
                for mode, label in (("retrieval", "Text"), ("knowledge_graph", "Graph")):
                    if mode not in result["metadata"]:
                        continue
                    references = result["metadata"][mode]["specialists"][specialist]
                    print(f"{label} evidence: {references['status']} ({references['citation_status']})")
                    for source in references["sources"]:
                        if source["evidence_id"] not in references["cited_evidence_ids"]:
                            continue
                        if mode == "retrieval":
                            print(f"{source['evidence_id']} {source['title']} — {source['url']}")
                        else:
                            print(f"{source['evidence_id']} {source['source_node']['name']} → "
                                  f"{source['target_node']['name']} ({source['display_relation']})")

        synthesis = result.get("consensus_output")
        if synthesis is not None:
            print("\n--- Specialist synthesis ---")
            print(synthesis.model_dump_json(indent=2))
        review = result.get("critic_output")
        if review is not None:
            print("\n--- Critic verification ---")
            print(review.model_dump_json(indent=2))
        status = result["metadata"]["status"]
        print(f"Workflow status: {status}")
        if status != "complete":
            failed = True
        for error in result["errors"]:
            print(error, file=sys.stderr)

    print("\nAll test cases processed.")
    return int(failed)


if __name__ == "__main__":
    parser = ArgumentParser(description="Run the existing synthetic cases with Gemini.")
    parser.add_argument("--rag", choices=MODES, help="Enable local specialist evidence retrieval.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--chunk-words", type=int, default=IndexConfig.chunk_words)
    parser.add_argument("--overlap-words", type=int, default=IndexConfig.overlap_words)
    parser.add_argument("--dimensions", type=int, default=IndexConfig.dimensions)
    parser.add_argument("--top-k", type=int, default=RetrievalConfig.top_k)
    parser.add_argument("--context-bytes", type=int, default=RetrievalConfig.context_bytes)
    parser.add_argument("--retrieval-timeout", type=float, default=RetrievalConfig.timeout_seconds)
    parser.add_argument("--kg", type=Path, help="Enable local graph evidence from this SQLite artifact.")
    parser.add_argument("--graph-context-bytes", type=int, default=GraphConfig.context_bytes)
    parser.add_argument("--graph-depth", type=int, default=GraphConfig.max_depth)
    parser.add_argument("--graph-timeout", type=float, default=GraphConfig.timeout_seconds)
    parser.add_argument("--consensus", choices=CONSENSUS_MODES, default="disabled")
    parser.add_argument("--debate-rounds", type=int, default=ConsensusConfig.max_rounds)
    parser.add_argument("--debate-participants", type=int, default=ConsensusConfig.max_participants)
    parser.add_argument("--debate-requests", type=int, default=ConsensusConfig.max_debate_requests)
    parser.add_argument("--synthesis-attempts", type=int, default=ConsensusConfig.synthesis_attempts)
    parser.add_argument("--consensus-context-bytes", type=int, default=ConsensusConfig.context_bytes)
    parser.add_argument("--consensus-timeout", type=float, default=ConsensusConfig.timeout_seconds)
    parser.add_argument("--critic", choices=CRITIC_MODES, default="disabled")
    parser.add_argument("--critic-retrieve-extra", action="store_true")
    parser.add_argument("--critic-max-claims", type=int, default=CriticConfig.max_claims)
    parser.add_argument("--critic-max-questions", type=int, default=CriticConfig.max_questions)
    parser.add_argument("--critic-max-retrievals", type=int, default=CriticConfig.max_retrieval_operations)
    parser.add_argument("--critic-max-attempts", type=int, default=CriticConfig.max_provider_attempts)
    parser.add_argument("--critic-stage-attempts", type=int, default=CriticConfig.attempts_per_stage)
    parser.add_argument("--critic-max-iterations", type=int, default=CriticConfig.max_iterations)
    parser.add_argument("--critic-context-bytes", type=int, default=CriticConfig.context_bytes)
    parser.add_argument("--critic-timeout", type=float, default=CriticConfig.timeout_seconds)
    arguments = parser.parse_args()
    config = None
    if arguments.rag:
        try:
            config = RetrievalConfig(
                mode=arguments.rag, corpus_path=arguments.corpus, index_path=arguments.index,
                index_config=IndexConfig(arguments.chunk_words, arguments.overlap_words, arguments.dimensions),
                top_k=arguments.top_k, context_bytes=arguments.context_bytes,
                timeout_seconds=arguments.retrieval_timeout,
            )
        except ValueError as exc:
            parser.error(str(exc))
    graph_config = None
    if arguments.kg:
        try:
            graph_config = GraphConfig(arguments.kg, context_bytes=arguments.graph_context_bytes,
                                       max_depth=arguments.graph_depth, timeout_seconds=arguments.graph_timeout)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        consensus_config = ConsensusConfig(
            mode=arguments.consensus, max_rounds=arguments.debate_rounds, max_participants=arguments.debate_participants,
            max_debate_requests=arguments.debate_requests, synthesis_attempts=arguments.synthesis_attempts,
            context_bytes=arguments.consensus_context_bytes, timeout_seconds=arguments.consensus_timeout,
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        critic_config = CriticConfig(
            mode=arguments.critic, retrieve_extra=arguments.critic_retrieve_extra,
            max_claims=arguments.critic_max_claims, max_questions=arguments.critic_max_questions,
            max_retrieval_operations=arguments.critic_max_retrievals,
            max_provider_attempts=arguments.critic_max_attempts, attempts_per_stage=arguments.critic_stage_attempts,
            max_iterations=arguments.critic_max_iterations, context_bytes=arguments.critic_context_bytes,
            timeout_seconds=arguments.critic_timeout,
        )
    except ValueError as exc:
        parser.error(str(exc))
    raise SystemExit(main(config, graph_config, consensus_config, critic_config))
