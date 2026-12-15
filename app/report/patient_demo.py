"""Exact-case educational assessments, archived replay, and retrieval-only intake."""

from hashlib import sha256
import json
from pathlib import Path

from app.gemini import ModelResponse

from .patient import PatientIntake

CASE_FIELDS = {
    "case_001": {"age": 45, "chief_complaint": "Persistent cough", "symptoms": "Wheezing and shortness of breath",
                 "duration": "Two weeks"},
    "case_002": {"age": 62, "chief_complaint": "Chest discomfort",
                 "symptoms": "Shortness of breath, dizziness, and occasional numbness in the left arm"},
    "case_003": {"age": 68, "chief_complaint": "Chest discomfort",
                 "symptoms": "Shortness of breath, dizziness, weakness, and abdominal discomfort",
                 "conditions": "Hypertension and diabetes"},
    "case_059": {"age": 59, "chief_complaint": "Chest pressure when climbing stairs",
                 "symptoms": "Shortness of breath during brisk walking", "duration": "Started yesterday"},
}

# Each entry ties the teaching assessment to recorded observations and an eligible corpus topic.
PREPARED = {
    "case_001": {
        "Pulmonology": (
            "Persistent cough, wheeze and breathlessness warrant a respiratory assessment.",
            "MODERATE", "Asthma or other causes of airway narrowing",
            ["Persistent cough", "Wheezing", "Shortness of breath for two weeks"],
            "Cough and wheeze can occur with asthma. The history alone cannot establish airflow obstruction or distinguish asthma from other causes.",
            ["Previous episodes, triggers, smoking or exposure history", "Assess oxygen saturation and lung exam; consider spirometry when appropriate"],
            "/asthma/symptoms",
        ),
    },
    "case_002": {
        "Cardiology": (
            "Chest discomfort with breathlessness and dizziness warrants urgent assessment.",
            "HIGH", "Acute coronary syndrome, a sudden reduction in blood flow to the heart",
            ["Chest discomfort", "Shortness of breath", "Dizziness"],
            "The reported symptoms overlap with cardiac warning signs. The onset, course and examination are unavailable.",
            ["Episode timing, severity and whether symptoms are ongoing", "Obtain clinical vital signs and assess whether ECG and cardiac biomarkers are indicated"],
            "/heart-attack/",
        ),
        "Neurology": (
            "Intermittent left-arm numbness with dizziness requires clarification alongside the chest symptoms.",
            "HIGH", "A transient neurological event if symptoms were sudden and focal",
            ["Occasional numbness in the left arm", "Dizziness"],
            "Unilateral numbness may be a neurological warning sign. Timing, associated weakness and examination are unknown.",
            ["Exact onset and distribution of numbness", "Assess for focal weakness, speech change or other neurological signs"],
            "/stroke/",
        ),
    },
    "case_003": {
        "Cardiology": (
            "Chest discomfort and breathlessness take priority, with hypertension and diabetes reported.",
            "HIGH", "Acute coronary syndrome, a sudden reduction in blood flow to the heart",
            ["Chest discomfort", "Shortness of breath", "Hypertension and diabetes"],
            "The associated dizziness and weakness do not establish the cause. Reported abdominal discomfort does not remove the need for urgent assessment.",
            ["Chest symptom onset, severity and triggers", "Assess whether ECG and cardiac biomarkers are indicated"],
            "/heart-attack/",
        ),
        "GeneralMedicine": (
            "Dizziness and weakness warrant checking for metabolic contributors while urgent cardiac causes are assessed.",
            "HIGH", "Low blood glucose as a possible contributor to weakness or dizziness",
            ["Diabetes", "Dizziness", "Weakness"],
            "Diabetes and these symptoms make a measured glucose level useful, but neither the glucose level nor medication history was provided.",
            ["Diabetes medicines, last meal and measured glucose", "Check whether bedside glucose assessment is indicated"],
            "/low-blood-glucose",
        ),
        "Gastroenterology": (
            "Abdominal discomfort is reported, with no location or meal-related pattern supplied.",
            "UNCERTAIN", None, ["Abdominal discomfort"],
            "The available details do not support naming a gastrointestinal cause.",
            ["Location, severity, relation to meals and associated gastrointestinal symptoms"],
            None,
        ),
    },
    "case_059": {
        "Cardiology": (
            "New chest pressure on climbing stairs with breathlessness during brisk walking warrants urgent assessment.",
            "HIGH", "A heart-related cause such as reduced blood flow to the heart",
            ["Chest pressure when climbing stairs", "Shortness of breath during brisk walking", "Symptoms started yesterday"],
            "Exertional chest pressure and breathlessness are consistent with possible heart-related symptoms. Timing, persistence at rest and objective test results are unknown.",
            ["Episode duration, response to rest, associated symptoms and current symptoms",
             "Assess vital signs and whether ECG and cardiac biomarkers are indicated"],
            "/coronary-heart-disease/symptoms",
        ),
        "Pulmonology": (
            "Exertional breathlessness also warrants clinical examination. The history provides no breathing measurements.",
            "UNCERTAIN", None, ["Shortness of breath during brisk walking"],
            "Breathlessness can arise from multiple systems. No wheeze, fever, oxygen level or chest examination was supplied.",
            ["Assess oxygen saturation and respiratory examination when clinically appropriate"],
            None,
        ),
    },
}

REPLAY = Path(__file__).resolve().parents[2] / "data" / "demo" / "historical-replay-v1.json"
PREPARED_NOTICE = "Offline demonstration · Prepared synthetic case assessment with local retrieval and automated checks."
REPLAY_NOTICE = "Offline demonstration · Historical model response replayed for this exact synthetic case. Local retrieval was performed today."
LIMITED_NOTICE = "Offline demonstration · Limited intake and retrieval. Full specialist assessment is unavailable for this case."


def match_case(intake: PatientIntake):
    clinical = intake.model_dump(exclude={"synthetic", "warning_signs"}, exclude_none=True)
    return next((key for key, data in CASE_FIELDS.items() if data == clinical), None)


def prepared_invoker(case_id, archive=None):
    roles = PREPARED[case_id]

    def invoke(request):
        stage = request.stage
        if stage == "planner":
            if archive:
                plan = archive["planner"]
                return ModelResponse({**plan, "specialist_tasks": [
                    {"specialist": role, "tasks": plan["reasoning_tasks"]} for role in plan["selected_specialists"]
                ]})
            return ModelResponse({
                "case_summary": f"{CASE_FIELDS[case_id]['chief_complaint']}. {CASE_FIELDS[case_id]['symptoms']}.",
                "complexity": ("LOW", "MEDIUM", "HIGH")[len(roles)-1], "selected_specialists": list(roles),
                "requires_multi_specialist": len(roles) > 1,
                "routing_rationale": "The teaching case includes reviews for the reported symptom domains.",
                "specialist_tasks": [{"specialist": role, "tasks": [entry[0]]} for role, entry in roles.items()],
            })
        if stage in roles:
            if archive:
                return ModelResponse(archive["specialists"][stage])
            assessment, risk, condition, findings, rationale, questions, source_url = roles[stage]
            text = request.prompt.partition("References (JSON array): ")[2].splitlines()
            refs = [ref["evidence_id"] for ref in json.loads(text[0]) if source_url and source_url in ref["url"]] if text else []
            return ModelResponse({
                "specialist": stage, "assessment": assessment, "risk_level": risk,
                "possible_conditions": [condition] if condition else [], "supporting_findings": findings,
                "missing_information": questions, "rationale": rationale,
                "limitations": ["Observed symptoms alone cannot confirm a cause."],
                "evidence_supported_conditions": [{"statement": condition, "evidence_ids": refs}] if condition and refs else [],
            })
        if stage.startswith("debate_"):
            payload = json.loads(request.prompt.split("Consensus data (JSON): ", 1)[1])
            return ModelResponse({"issue_id": payload["issue"]["id"], "specialist": payload["specialist"],
                                  "position": "uncertain"})
        if stage == "consensus":
            return ModelResponse({"hypotheses": []})
        if stage == "critic_answer":
            payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
            return ModelResponse({"answers": [{"question_id": item["question_id"],
                                              "summary": "No independent semantic assessment was performed offline."}
                                             for item in payload["questions"]]})
        if stage == "critic_compare":
            payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
            return ModelResponse({"findings": [{"claim_id": item["claim"]["id"], "verdict": "insufficient",
                                                "rationale": "Local retrieval provides context. No independent clinical verification was performed.",
                                                "action": "clinical_review"} for item in payload["comparisons"]]})
        if stage.startswith("critic_refine_"):
            return ModelResponse({"operations": []})
        raise ValueError("Unexpected offline demonstration stage.")

    return invoke


def replay_case(case_id, original):
    cases = json.loads(REPLAY.read_text(encoding="utf-8"))["cases"]
    result = cases.get(case_id)
    if result and result["case_sha256"] == sha256(original.encode()).hexdigest():
        return result
    return None
