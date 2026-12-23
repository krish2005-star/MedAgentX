import {expect,test} from '@playwright/test'
import {readFileSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'

const directory=process.env.MEDAGENTX_PRESERVED_D1
test('preserved genuine D1 report, deterministic review and responsive downloads',async({page},info)=>{
  test.skip(!directory,'Set MEDAGENTX_PRESERVED_D1 to the private genuine D1 result directory.')
  const read=(name:string)=>readFileSync(join(directory!,name))
  const run=JSON.parse(read('run-status.json').toString())
  const report=JSON.parse(read('report.json').toString())
  const patient=JSON.parse(read('patient-report.json').toString())
  const notice='Preserved genuine D1 result — browser verification fixture; no new inference.'
  const output=process.env.MEDAGENTX_VISUAL_DIR??info.outputDir
  mkdirSync(output,{recursive:true})
  const errors:string[]=[]
  page.on('pageerror',error=>errors.push(error.message))
  let submissions=0
  await page.route('**/api/v1/patient-assessments/local',async route=>{
    submissions++
    expect(route.request().postDataJSON()).toMatchObject({synthetic:true,age:54,
      chief_complaint:'Cough, wheezing, and shortness of breath',symptoms:'Reports asthma and intermittent wheezing.'})
    await route.fulfill({status:202,json:run})
  })
  await page.route('**/api/v1/runs/'+run.run_id+'**',async route=>{
    const path=new URL(route.request().url()).pathname
    expect(route.request().method()).toBe('GET')
    if(path.endsWith('/patient-report/pdf')){
      await route.fulfill({contentType:'application/pdf',body:read('patient-report.pdf')})
    }else if(path.endsWith('/patient-report')){
      await route.fulfill({json:{...patient,notice:notice+' '+patient.notice}})
    }else if(path.endsWith('/report/markdown')){
      await route.fulfill({contentType:'text/markdown',body:read('report.md')})
    }else if(path.endsWith('/report')){
      await route.fulfill({json:report})
    }else{
      await route.fulfill({json:run})
    }
  })
  await page.setViewportSize({width:1440,height:1000})
  await page.goto('/research.html')
  await expect(page.getByRole('button',{name:'Backend ready'})).toBeVisible()
  await page.screenshot({path:join(output,'dashboard-desktop.png'),fullPage:true})
  await page.getByRole('button',{name:'New case',exact:true}).last().click()
  await page.screenshot({path:join(output,'case-configuration-desktop.png'),fullPage:true})
  await page.getByRole('navigation',{name:'Workspace'}).getByRole('button',{name:'History',exact:true}).click()
  await page.screenshot({path:join(output,'history-desktop.png'),fullPage:true})
  await page.getByRole('navigation',{name:'Workspace'}).getByRole('button',{name:'Laboratory',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Current corrected offline experiment',exact:false})).toBeVisible()
  await page.screenshot({path:join(output,'research-laboratory-desktop.png'),fullPage:true})
  await page.getByRole('navigation',{name:'Workspace'}).getByRole('button',{name:'Dashboard',exact:true}).click()
  await page.getByRole('button',{name:'Research Workspace',exact:true}).click()
  await page.screenshot({path:join(output,'research-dashboard-desktop.png'),fullPage:true})
  await page.getByRole('button',{name:'Clinical Case Workspace',exact:true}).click()
  await page.getByRole('button',{name:'Enter a new patient case'}).click()
  await page.getByLabel('Age').fill('54')
  await page.getByLabel('Chief complaints').fill('Cough, wheezing, and shortness of breath')
  await page.getByLabel('Symptoms',{exact:true}).fill('Reports asthma and intermittent wheezing.')
  await page.getByLabel('I confirm all details are synthetic.').check()
  await page.screenshot({path:join(output,'patient-intake-desktop.png'),fullPage:true})
  await page.route('**/api/v1/capabilities',async route=>{
    const response=await route.fetch()
    await route.fulfill({response,json:{...await response.json(),local_patient_available:true}})
  })
  await page.getByRole('button',{name:'Backend ready'}).click()
  await expect(page.getByRole('button',{name:'Run approved local assessment'})).toBeVisible()
  await page.getByRole('button',{name:'Run approved local assessment'}).click()
  await expect(page.getByText(notice,{exact:false})).toBeVisible()
  await expect(page.getByText('Local model invocations: 3')).toBeVisible()
  await expect(page.getByText('Consensus: deterministic aggregation · complete')).toBeVisible()
  await expect(page.getByText('Critic: structural and provenance checks · passed.',{exact:false})).toBeVisible()
  await expect(page.getByText('No validated differential assessment is available.',{exact:true})).toBeVisible()
  await page.screenshot({path:join(output,'d1-patient-report-desktop.png'),fullPage:true})
  const pending=page.waitForEvent('download')
  await page.getByRole('button',{name:'Download medical PDF'}).click()
  const pdf=await pending
  expect(readFileSync((await pdf.path())!)).toEqual(read('patient-report.pdf'))
  await page.getByRole('button',{name:'Research Workspace',exact:true}).click()
  await expect(page.getByText(notice,{exact:false})).toBeVisible()
  await page.getByRole('button',{name:'Workflow trace'}).click()
  await expect(page.getByText('Deterministic aggregation · no model call')).toBeVisible()
  await expect(page.getByText('Structural/provenance checks · passed · no semantic verification')).toBeVisible()
  await page.screenshot({path:join(output,'d1-workflow-desktop.png'),fullPage:true})
  await page.getByRole('button',{name:'Clinical report'}).click()
  await page.getByRole('button',{name:'Overview',exact:true}).click()
  await expect(page.getByText('No validated differential assessment is available.',{exact:true})).toBeVisible()
  await page.getByRole('button',{name:'Specialists',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Pulmonology',exact:true})).toBeVisible()
  await page.screenshot({path:join(output,'d1-specialists-desktop.png'),fullPage:true})
  await page.getByRole('button',{name:'Evidence',exact:true}).click()
  await expect(page.getByText('Retrieved reference; no specialist citation recorded.').first()).toBeVisible()
  await page.screenshot({path:join(output,'d1-evidence-desktop.png'),fullPage:true})
  await page.getByRole('button',{name:'Consensus',exact:true}).click()
  await expect(page.getByText('Unresolved',{exact:true}).first()).toBeVisible()
  await page.screenshot({path:join(output,'d1-consensus-desktop.png'),fullPage:true})
  await page.getByRole('button',{name:'Critic',exact:true}).click()
  await expect(page.getByText('No semantic verification was performed.',{exact:false})).toBeVisible()
  await page.screenshot({path:join(output,'d1-critic-desktop.png'),fullPage:true})
  const jsonDownload=page.waitForEvent('download')
  await page.getByRole('button',{name:'JSON',exact:true}).click()
  expect(JSON.parse(readFileSync((await (await jsonDownload).path())!,'utf8'))).toEqual(report)
  await page.setViewportSize({width:390,height:844})
  await page.getByRole('button',{name:'Clinical Case Workspace',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Medical assessment',exact:true})).toBeVisible()
  await page.screenshot({path:join(output,'d1-patient-report-mobile.png'),fullPage:true})
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1)).toBe(true)
  await page.getByRole('navigation',{name:'Workspace'}).getByRole('button',{name:'Dashboard',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Clinical overview'})).toBeVisible()
  await page.unroute('**/api/v1/capabilities')
  await page.getByRole('button',{name:'Backend ready'}).click()
  await expect(page.getByText('Gated / unavailable',{exact:true})).toBeVisible()
  await page.screenshot({path:join(output,'dashboard-mobile.png'),fullPage:true})
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1)).toBe(true)
  expect(submissions).toBe(1)
  expect(errors).toEqual([])
})
