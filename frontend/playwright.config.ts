import {defineConfig} from '@playwright/test'
import {tmpdir} from "node:os"
import {join} from "node:path"
import {mkdtempSync} from "node:fs"
export default defineConfig({
  testDir:'e2e', testIgnore:'portal.spec.ts', workers:1, timeout:30000,
  use:{baseURL:'http://127.0.0.1:15173',acceptDownloads:true,
    launchOptions:{executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE}},
  webServer:[
    {command:'.venv/bin/python -B -m uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 18080 --no-access-log',cwd:'..',url:'http://127.0.0.1:18080/health/live',env:{MEDAGENTX_ARCHIVE_PATH:join(mkdtempSync(join(tmpdir(),"medagentx-e2e-")),"history.sqlite"),MEDAGENTX_API_CORS_ORIGINS:"http://127.0.0.1:15173",MEDAGENTX_API_ENABLE_LIVE:'false',MEDAGENTX_API_ENABLE_PATIENT_DEMO:'false',GOOGLE_API_KEY:'',GEMINI_API_KEY:''}},
    {command:'npm run dev -- --port 15173',env:{MEDAGENTX_RESEARCH_UI:'1',VITE_API_BASE_URL:"http://127.0.0.1:18080"},url:'http://127.0.0.1:15173'},
  ],
})
