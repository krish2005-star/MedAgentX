import {defineConfig} from '@playwright/test'
import {mkdtempSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'

export default defineConfig({
  testDir:'e2e',testMatch:'portal.spec.ts',workers:1,timeout:90_000,
  use:{baseURL:'http://127.0.0.1:15174',launchOptions:{executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE}},
  webServer:[
    {command:'.venv/bin/python -B -m uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 18083 --no-access-log',
     cwd:'..',url:'http://127.0.0.1:18083/health/live',
     env:{MEDAGENTX_PORTAL_ROOT:mkdtempSync(join(tmpdir(),'medagentx-portal-')),
       MEDAGENTX_PORTAL_CLINICIAN_INVITE_CODE:'test-clinician-invite-code-2026-private',
       MEDAGENTX_API_CORS_ORIGINS:'http://127.0.0.1:15174',MEDAGENTX_API_ENABLE_LIVE:'false',MEDAGENTX_API_ENABLE_PATIENT_DEMO:'false'}},
    {command:'npm run dev -- --port 15174',url:'http://127.0.0.1:15174',
     env:{MEDAGENTX_PORTAL_PROXY:'http://127.0.0.1:18083',MEDAGENTX_RESEARCH_UI:'0'}},
  ],
})
