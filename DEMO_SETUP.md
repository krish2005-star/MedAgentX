# Run the MedAgentX demonstration

Extract the ZIP and open a terminal in the `MedAgentX` folder. The Patient Workspace accepts manual entry of any synthetic case. No Gemini account or API key is needed for offline execution. An exact match to a prepared case gets a prepared assessment. An unmatched case gets a limited report with the entered facts, safety screening, retrieved references where available, and guidance for professional review. Both paths can download a medical PDF.

## Install the backend

Install **64-bit CPython 3.14** and use a current browser. The demo was prepared with Python 3.14.4 on Linux x86-64. The Python requirements install FastAPI, Uvicorn, LangGraph, Pydantic, NumPy, ReportLab and related libraries. SQLite comes with Python.

On Linux or macOS:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, if the Python launcher is available:

```powershell
py -3.14 -m venv .venv
```

On Linux x86-64 with glibc, the ZIP's `demo-wheelhouse` folder lets you install the pinned dependencies without network access:

```bash
python -m pip install --no-index --only-binary=:all: --require-hashes --find-links demo-wheelhouse -r demo-wheelhouse/requirements-linux-x86_64-cp314.lock
python -m pip check
```

For a Git checkout or other platforms, install from the package index. Windows and macOS setup commands are provided for convenience and were not exercised for this release.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
```

On Windows, replace `python` in those two commands with `& .\.venv\Scripts\python.exe` when running them in PowerShell.

## Start the two local servers

**Terminal 1 · API**

From the project root with the virtual environment active on Linux or macOS:

```bash
export MEDAGENTX_API_ENABLE_LIVE=false MEDAGENTX_API_ENABLE_PATIENT_DEMO=false
export MEDAGENTX_API_CORS_ORIGINS=http://127.0.0.1:5173
export GOOGLE_API_KEY= GEMINI_API_KEY=
python -B -m uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --no-access-log
```

On Windows PowerShell:

```powershell
$env:MEDAGENTX_API_ENABLE_LIVE = 'false'
$env:MEDAGENTX_API_ENABLE_PATIENT_DEMO = 'false'
$env:MEDAGENTX_API_CORS_ORIGINS = 'http://127.0.0.1:5173'
& .\.venv\Scripts\python.exe -B -m uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --no-access-log
```

Keep the API terminal open. [API readiness](http://127.0.0.1:8000/health/ready) should show `ready: true`, `mock: ready`, `live: disabled`, and both evidence artifacts available.

**Terminal 2 · Web app**

The ZIP includes a production frontend. From the project root, use the same Python installation:

```bash
python3.14 -m http.server 5173 --bind 127.0.0.1 --directory frontend/dist
```

On Windows PowerShell, use `py -3.14` in place of `python3.14`. From a Git checkout, install Node.js 22 and npm, then build or start the frontend from source. For development on Linux or macOS:

```bash
cd frontend
npm ci
VITE_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

In PowerShell, set `$env:VITE_API_BASE_URL = 'http://127.0.0.1:8000'` on its own line before `npm run dev`. `npm ci` installs the pinned frontend dependencies, including React and Vite.

Open [MedAgentX](http://127.0.0.1:5173/). Use the `127.0.0.1` addresses above so they match the API's allowed frontend origin. If either port is occupied, stop its previous local server if it belongs to you. If you must use a different API port, rebuild or run the source frontend with the matching `VITE_API_BASE_URL`.

## Present the demo

1. Open **Dashboard** in the **Clinical Case Workspace**, then choose **Enter a new patient case**. The sidebar **New Case** entry opens the bundled research workflow.
2. Enter a fictional case of your choice. Supply at least a chief complaint or symptoms. Enter age, duration, medical history, or other details when relevant. Leave unknown fields blank.
3. Check **I confirm all details are synthetic**. Leave **Replay an archived response** unchecked for a new case. Choose **Run offline assessment**. The app sets the workflow automatically.
4. Show the patient-reported facts, safety guidance, retrieved evidence and limitations, then click **Download medical PDF**. When no prepared case matches, the report explains that full specialist assessment is unavailable and omits a differential diagnosis.
5. For an optional comparison, run one of the exact prepared cases listed in [the patient demonstration guide](PATIENT_DEMO_SETUP.md). Open **Research Workspace** to show the technical trace separately.

The ZIP includes actual offline demonstration reports, downloaded PDFs, and screenshots in `demo-backup/`. These examples illustrate the workflow. Clinical accuracy and benefit remain unmeasured.

## Verify locally

From the project root with the Python environment active:

```bash
python -m pip check
python -m pytest -q
```

Keep pytest in its default offline mode. From `frontend/` with Node.js installed, use `npm test`, `npm run lint`, `npm run check`, and `npm run build` to check a source checkout.
# Quick local portal launch

Use `./start-medagentx.sh` from the repository root. The default is offline and does not load a generation model or enable Gemini. See [START_MEDAGENTX.md](START_MEDAGENTX.md) for prerequisites, persistent data location, log paths, alternate localhost ports, and the separate existing-approval invocation.
