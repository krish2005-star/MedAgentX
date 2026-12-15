# Present an unseen synthetic case in MedAgentX

Use the current checkout. The previously shared December 15 ZIP contains the earlier bundled-case demo. The current source adds offline intake reports and PDF downloads.

## Start the application offline

In terminal 1, from the project root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
export MEDAGENTX_API_ENABLE_LIVE=false
export MEDAGENTX_API_ENABLE_PATIENT_DEMO=false
export GOOGLE_API_KEY= GEMINI_API_KEY=
python -B -m uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --no-access-log
```

In terminal 2, from the project root with Node.js 22 and npm installed:

```bash
cd frontend
npm ci
VITE_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

Open [MedAgentX](http://127.0.0.1:5173/), then choose **Enter a new patient case**. Enter one row below exactly, leave the other details blank, check the synthetic-data confirmation, and click **Run offline assessment**. Download the PDF from the report. Switch to **Research Workspace** to show the advanced profile and trace separately.

| Case | Age | Chief complaints | Symptoms | Duration | Medical conditions |
| --- | ---: | --- | --- | --- | --- |
| Case 001 | 45 | Persistent cough | Wheezing and shortness of breath | Two weeks | |
| Case 002 | 62 | Chest discomfort | Shortness of breath, dizziness, and occasional numbness in the left arm | | |
| Case 003 | 68 | Chest discomfort | Shortness of breath, dizziness, weakness, and abdominal discomfort | | Hypertension and diabetes |
| Case 059 | 59 | Chest pressure when climbing stairs | Shortness of breath during brisk walking | Started yesterday | |

For the main demonstration, use Case 059. Show its urgent warning, reported facts, provisional heart-related possibility, Cardiology and Pulmonology findings, evidence references, and missing information. For an archived comparison, enter Case 001 or 002 exactly and check **Replay an archived response**. The report identifies the historical source and distinguishes it from today's retrieval. Change one detail, leave replay unchecked, and rerun to show how an unmatched case gets local context and safety guidance without a differential diagnosis.

The same structured patient report supplies the screen and PDF. Prepared specialist responses are authored educational content. Local consensus and Critic handling preserve uncertainty without independently confirming medical conclusions. The older **New case** research workflow retains its original regression fixtures.

## Prepare a live approval proposal offline

Create a private JSON file at `.medagentx/patient-demo/intake.json` for a single fictional case. The following example is suitable for requesting approval, subject to a review of retrieval coverage:

```json
{
  "age": 59,
  "chief_complaint": "Chest pressure when climbing stairs",
  "symptoms": "Shortness of breath during brisk walking",
  "duration": "Started yesterday",
  "synthetic": true
}
```

The form must match the approved clinical field values. The offline proposal fingerprints the normalized case, the corpus, the graph artifact, the advanced profile, source code, SDK versions, and possible stage prompt and schema bindings.

```bash
umask 077
mkdir -p .medagentx/patient-demo
python -c 'from pathlib import Path; from app.report.demo import demo_graph; demo_graph(Path(".medagentx/patient-demo/development.sqlite"))'
python -m app.api.patient_live \
  .medagentx/patient-demo/intake.json \
  data/evidence/development-v1.json \
  .medagentx/patient-demo/development.sqlite \
  > .medagentx/patient-demo/proposal.json
```

The proposal is a review artifact. The live path additionally requires explicit permission to send the exact case and development corpus excerpts and graph context to Google for a synthetic educational demonstration. Confirm current model access, the permitted model revision, usage-tier and pricing terms, current Pacific-day project usage, request and input-token headroom, and a pause on other project traffic. Review evidence licensing and processing rights for the proposed premises. Agree on input/output token bounds, wire-size and provider-overhead allowances, and a maximum spend reservation before approving a dispatch.

Google lists structured output support for `gemini-3.5-flash-lite`. Standard paid list prices are US$0.30 per million input tokens and US$2.50 per million output tokens, including thinking. Its listed free-tier price is zero where available. The approval policy uses a conservative positive cost reservation even when the account is free tier. Google restricts clinical practice and providing medical advice, and unpaid-service data may be used for product improvement under applicable terms. Use this workflow only for the supervised synthetic demonstration. [Model and pricing](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) · [Project quotas](https://aistudio.google.com/docs/rate-limits) · [Gemini API terms](https://aistudio.google.com/docs/terms)

The advanced profile can use up to **13 dispatched requests** including the planner, all five specialist slots, two debate turns, one synthesis and four Critic operations. This path uses a single attempt per stage. The guarded transport and shared quota ledger enforce a ceiling of 10 requests per minute, 400 per Pacific day less confirmed prior usage and reservations, and an approved rolling input-token cap of at most 250,000. Set lower limits if the current dashboard requires them. At 10 requests per minute, 13 requests require at least 72 seconds of dispatch spacing before the last response. The default workflow allowance is 180 seconds. Actual tokens, elapsed time and cost remain unknown until an approved run. Missing provider usage stays unknown.

## Start the bounded live demo only after approval

With the reviewed approval stored privately at `.medagentx/patient-demo/approval.json`, the operator must set an independently verified SHA-256 digest. The approval must be fresh within 15 minutes of the quota verification. It uses the fields validated by `Approval` and `Limits` in `evaluation/stage_b_policy.py`, with `kind: patient-demo-v1` and the single patient schedule from the proposal. Stage B's own approval and checkpoint are separate. Keep the API key in the existing ignored `.env`, with `PLANNER_MODEL=gemini-3.5-flash-lite` and the specialist model blank or set to the same model. Remove empty key overrides from your shell if previously used for offline startup.

```bash
unset GOOGLE_API_KEY GEMINI_API_KEY
export MEDAGENTX_API_ENABLE_LIVE=false
export MEDAGENTX_API_ENABLE_PATIENT_DEMO=true
export MEDAGENTX_API_GRAPH_ARTIFACT_PATH="$PWD/.medagentx/patient-demo/development.sqlite"
export MEDAGENTX_PATIENT_APPROVAL="$PWD/.medagentx/patient-demo/approval.json"
export MEDAGENTX_PATIENT_APPROVAL_SHA256='<independently verified SHA-256>'
python -B -m uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --no-access-log
```

Enter the reviewed case in the Patient Workspace. The server selects the advanced profile. The app shows safety guidance before queuing, then presents the patient report and PDF. Switch to **Research Workspace** for verification details and JSON and Markdown exports. The document is a synthetic research assessment for qualified review.

This checkpoint authorizes one run on this host. A stopped run needs reconciliation and new authorization before any subsequent live test.
