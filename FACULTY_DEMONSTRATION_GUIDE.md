# MedAgentX faculty demonstration procedure

This procedure supports a faculty-selected synthetic case. It is **not currently cleared for genuine execution**: the previous automatic approval-review rejection remains unresolved. Do not create an approval or submit an assessment until that review is formally cleared through the supported platform review channel and a fresh one-use authorization for the exact case is issued.

## Controlled verification status — 31 December 2026

Owner-reported Kubuntu results: backend **991 passed, 5 intentionally skipped Gemini tests, 0 failed**; frontend unit **19 passed**; portal Playwright **4 passed in 21.9 seconds** against the corrected backend. The browser tests used **mock mode**. TypeScript, ESLint, production build and OpenAPI comparisons passed. That is 1,014 passing tests across the three suites. These results verify controlled software behavior only; they do not establish genuine inference, clinical accuracy, or clinical benefit. Genuine D-CUSTOM v8 execution has not occurred and remains blocked at the unresolved approval-review boundary.

## A. Start the offline portal

From Kubuntu:

```bash
cd ~/FINAL_PROJECT/MedAgentX
source .venv/bin/activate
./start-medagentx.sh
```

Open <http://127.0.0.1:5173/>. The launcher prints `offline` mode, starts only localhost services, leaves genuine model inference disabled, and preserves portal data under `.medagentx/patient-portal/`. Press **Ctrl+C** in the launcher terminal to stop only the processes it started. This is a controlled/mock presentation path; it must not be described as genuine model execution.

## B. Prepare a faculty-selected synthetic case for authorized local execution

The case does not need to be D1–D4 or preconfigured in the application. Authorization is bound to one exact normalized intake at a time:

1. The faculty member chooses wholly fictional patient information and gives the exact intake fields to the local operator.
2. The operator stores that exact `PatientIntake` JSON in a private directory. Set `synthetic` to `true`; include only details the faculty member intends to submit.
3. Generate a proposal only:

   ```bash
   cd ~/FINAL_PROJECT/MedAgentX
   source .venv/bin/activate
   umask 077
   install -d -m 700 .medagentx/operator-proposals/faculty-case
   # Create intake.json with a secure local editor. Do not put it in Git.
   chmod 600 .medagentx/operator-proposals/faculty-case/intake.json
   python -m app.local_patient \
     --proposal-intake .medagentx/operator-proposals/faculty-case/intake.json \
     --capture-raw-synthetic-responses \
     > .medagentx/operator-proposals/faculty-case/proposal.json
   chmod 600 .medagentx/operator-proposals/faculty-case/proposal.json
   sha256sum .medagentx/operator-proposals/faculty-case/intake.json \
     .medagentx/operator-proposals/faculty-case/proposal.json
   ```

4. Submit the proposal to the supported approval-review process. This CLI does not create approval. The portal cannot authorize a model run or accept a filesystem path. If reviewer clearance or a fresh exact-case approval is missing, stop and use offline/mock mode.
5. Immediately before an approved run, verify the proposal and intake digests again, recheck source/model/runtime/evidence seals, memory admission, worker lock and ports. Never reuse a consumed or expired approval.

## C. Run and review one approved case

Only after formal review clearance and fresh one-use authorization, launch with the exact approved file and its raw-file digest:

```bash
cd ~/FINAL_PROJECT/MedAgentX
source .venv/bin/activate
./start-medagentx.sh \
  --local-approval /absolute/path/to/approved-local.json \
  --approval-sha256 <verified-64-character-sha256>
```

Confirm the startup banner says `approved-local`. Sign in with the faculty’s patient account, enter the exact case fields bound by the proposal, complete the synthetic-case and safety confirmations, then submit **once**. The Planner chooses specialists dynamically. Show the patient-friendly integrated report, evidence and limitations, save/history entry, and PDF download. A degraded, failed-upstream, incomplete, or semantically partial status must be described as such; do not present it as successful completion.

Capture actual stage status, selected specialists, evidence sources and citations, Consensus/Critic/reassessment outcomes, attempts, token usage, timings, memory and cleanup from the saved execution record. Do not invent missing metrics. Successful software execution does not establish clinical accuracy.

## D. Clinician review

Clinician registration requires the local operator’s private `MEDAGENTX_PORTAL_CLINICIAN_INVITE_CODE` (minimum 24 characters). Configure it securely in the operator’s environment before launch; do not put the secret in Git or a shared terminal transcript. The invite gate is not identity verification. The patient shares only the saved assessment with the clinician’s account email. The clinician signs in, opens that specifically shared record, reviews the patient and technical report, and records observations or requested information/investigations. The patient then opens the same assessment’s review history. Revocation remains available to the patient.

## Shutdown and persistence

Press **Ctrl+C** in the terminal running `start-medagentx.sh`. Do not kill unrelated processes if a port is occupied; inspect its owner or choose supported free localhost ports with `MEDAGENTX_BACKEND_PORT` and `MEDAGENTX_FRONTEND_PORT`. Portal records and uploads remain in `.medagentx/patient-portal/`.

## Current constraints

- The previous automatic approval-review rejection has no review/appeal tool exposed in this agent session. This is the current blocker to genuine execution.
- Each independently chosen case requires its own proposal and one-use approval; a generic or wildcard approval is not supported.
- The private OpenFDA corpus contains ten generic-ingredient labels and is not comprehensive or a patient-specific medication-safety checker.
- Owner-reported Kubuntu controlled browser verification passed all four Playwright tests in 21.9 seconds against the corrected backend, using mock mode. This does not establish genuine inference or clinical accuracy.
- Clinician invite codes do not establish professional credentials. This is an academic prototype, not clinical validation or a production medical service.
