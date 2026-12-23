import {expect,test} from '@playwright/test'
for(const [caseId,profile] of [['case_001','basic'],['case_002','advanced-research'],['case_003','evidence-grounded']]){
  test(`${caseId} runs under ${profile}`,async({page})=>{
    if(caseId==='case_003') await page.setViewportSize({width:390,height:844})
    await page.goto('/research.html')
    await expect(page.getByRole('button',{name:'Backend ready'})).toBeVisible()
    await page.getByRole('button',{name:'New case',exact:true}).last().click()
    await page.getByLabel('Synthetic case').selectOption(caseId)
    await page.getByRole('button',{name:'Configure workflow'}).click()
    await page.getByLabel('Workflow profile').selectOption(profile)
    await page.getByRole('button',{name:'Review case',exact:true}).click()
    await page.getByRole('button',{name:'Submit case'}).click()
    await expect(page.getByText('Mock demonstration', {exact:false})).toBeVisible()
    await expect(page.locator('.notice').filter({hasText:'Qualified clinical review'})).toBeVisible()
    await page.getByRole('button',{name:'Specialists',exact:true}).click()
    for(const role of ['Pulmonology','Cardiology','Neurology','Gastroenterology','GeneralMedicine']){
      await expect(page.getByRole('heading',{name:role,exact:true})).toBeVisible()
    }
    if(caseId==='case_002'){
      if(process.env.MEDAGENTX_SCREENSHOT) await page.screenshot({path:process.env.MEDAGENTX_SCREENSHOT,fullPage:true})
      await expect(page.getByText('HIGH · Cardiology')).toBeVisible()
      await page.getByRole('button',{name:'Evidence',exact:true}).click()
      await expect(page.getByRole('heading',{name:'Directed graph association'})).toBeVisible()
      await page.getByRole('button',{name:'Consensus',exact:true}).click()
      await expect(page.getByRole('heading',{name:'Consensus and debate'})).toBeVisible()
      await page.getByRole('button',{name:'Critic',exact:true}).click()
      await expect(page.getByRole('heading',{name:'Verification coverage'})).toBeVisible()
      for(const format of ['JSON','Markdown']){
        const pending=page.waitForEvent('download')
        await page.getByRole('button',{name:format,exact:true}).click()
        expect((await pending).suggestedFilename()).toMatch(/^medagentx-report\.(json|md)$/)
      }
    }
    await page.getByRole('button',{name:'Delete run'}).click()
    await expect(page.getByRole('heading',{name:'Clinical overview'})).toBeVisible()
  })
}

test('reports an expired run and allows a new explicit submission without an automatic replacement',async({page})=>{
  let submissions=0
  let expiredUrl:string|undefined
  page.on('request',request=>{if(request.method()==='POST'&&request.url().endsWith('/runs'))submissions++})
  await page.route('**/api/v1/runs/*',async route=>{
    if(route.request().method()==='GET'){
      expiredUrl??=route.request().url()
      if(route.request().url()===expiredUrl){
        await route.fulfill({status:404,json:{code:'not_found'}})
        return
      }
    }
    await route.continue()
  })
  await page.goto('/research.html')
  await expect(page.getByRole('button',{name:'Backend ready'})).toBeVisible()
  await page.getByRole('button',{name:'New case',exact:true}).last().click()
  await page.getByRole('button',{name:'Configure workflow'}).click()
  await page.getByRole('button',{name:'Review case',exact:true}).click()
  await page.getByRole('button',{name:'Submit case'}).click()
  await expect(page.getByRole('alert')).toContainText('expired')
  await page.getByRole('button',{name:'Refresh status'}).click()
  await expect(page.getByRole('alert')).toContainText('expired')
  expect(submissions).toBe(1)
  await page.getByRole('navigation',{name:'Workspace',exact:true}).getByRole('button',{name:'New Case'}).click()
  await page.getByRole('button',{name:'Configure workflow'}).click()
  await page.getByRole('button',{name:'Review case',exact:true}).click()
  await page.getByRole('button',{name:'Submit case'}).click()
  await expect(page.getByText('Mock demonstration', {exact:false})).toBeVisible()
  expect(submissions).toBe(2)
})

test('shows report loading while the completed report is being fetched',async({page})=>{
  let releaseReport!:()=>void
  const holdReport=new Promise<void>(resolve=>{releaseReport=resolve})
  await page.route('**/api/v1/runs/*/report',async route=>{
    await holdReport
    await route.continue()
  })
  try {
    await page.goto('/research.html')
    await expect(page.getByRole('button',{name:'Backend ready'})).toBeVisible()
    await page.getByRole('button',{name:'New case',exact:true}).last().click()
    await page.getByRole('button',{name:'Configure workflow'}).click()
    await page.getByRole('button',{name:'Review case',exact:true}).click()
    await page.getByRole('button',{name:'Submit case'}).click()
    await expect(page.getByRole('status').filter({hasText:'Loading report'})).toBeVisible()
  } finally {
    releaseReport()
  }
  await expect(page.getByText('Mock demonstration', {exact:false})).toBeVisible()
})

for(const outcome of ['partial','validation_failed']){
  test(`surfaces a controlled ${outcome} report`,async({page})=>{
    await page.route('**/api/v1/runs/*/report',async route=>{
      const response=await route.fetch()
      const report=await response.json()
      report.status=outcome
      if(outcome==='validation_failed')Object.assign(report,{validation_status:'failed',source:'execution_only',validation_errors:['controlled_fixture']})
      await route.fulfill({response,json:report})
    })
    await page.goto('/research.html')
    await expect(page.getByRole('button',{name:'Backend ready'})).toBeVisible()
    await page.getByRole('button',{name:'New case',exact:true}).last().click()
    await page.getByRole('button',{name:'Configure workflow'}).click()
    await page.getByRole('button',{name:'Review case',exact:true}).click()
    await page.getByRole('button',{name:'Submit case'}).click()
    await expect(page.locator('.pill')).toContainText(outcome)
    if(outcome==='validation_failed'){
      await expect(page.getByRole('heading',{name:'Execution details'})).toBeVisible()
      await expect(page.getByRole('heading',{name:'Active hypotheses'})).toHaveCount(0)
    }else await expect(page.getByRole('heading',{name:'Active hypotheses'})).toBeVisible()
  })
}
