# Start MedAgentX

From the repository root, use the project virtual environment and installed frontend dependencies:

```bash
./start-medagentx.sh
```

The default mode is offline. It starts the authenticated patient portal at `http://127.0.0.1:5173/`, binds both services to loopback, disables Gemini and other live provider execution, and does not start the local generation model. Press Ctrl+C to stop the two servers started by the script. Logs are written to `.medagentx/logs/backend.log` and `.medagentx/logs/frontend.log`.

The launcher requires `.venv` with `requirements-api.txt` installed, Node.js/npm, and `frontend/node_modules` installed with `npm ci`. It checks both ports before startup. If a port is in use, set `MEDAGENTX_BACKEND_PORT` or `MEDAGENTX_FRONTEND_PORT` to a free localhost port. The Vite API proxy follows the selected backend port.

## Existing approved local execution

To expose the existing approved-local action, supply the already reviewed private approval file and its independently verified raw-file SHA-256:

```bash
./start-medagentx.sh \
  --local-approval /absolute/path/to/approved-local.json \
  --approval-sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
```

The launcher validates the file and digest and passes them to the existing `LocalPatientPilot`. It does not create, replace, or renew approvals. The existing one-use approval is consumed only by its authorized assessment path. Never reuse a consumed approval. Approval scope, expiry, exact intake, model/evidence bindings, memory admission and worker safeguards remain enforced by the existing pilot.

## Persistent patient data

The portal database and uploaded documents are stored under `.medagentx/patient-portal` by default. Set `MEDAGENTX_PORTAL_ROOT` before launch to select another persistent local directory. The launcher does not remove this directory on shutdown.

## Assets needed after a fresh clone

The source checkpoint does not include local model or evidence payloads. Approved-local execution requires the exact pinned Qwen3-4B model and runtime, BGE model and isolated encoder environment, sealed MedlinePlus BM25/BGE index, and sealed PrimeKG clinical SQLite artifact. Keep their local installation paths and integrity sidecars consistent with the approved proposal. Do not copy approval files into the repository. Without these assets, the portal can still start in offline mode, while approved-local mode remains unavailable.
