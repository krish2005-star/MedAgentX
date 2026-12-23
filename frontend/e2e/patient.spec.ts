import {expect,test} from '@playwright/test'

test('new patient intake offers local safety guidance without workflow configuration',async({page})=>{
  const external:string[]=[]
  const errors:string[]=[]
  page.on('request',request=>{
    if(new URL(request.url()).hostname!=='127.0.0.1')external.push(request.url())
  })
  page.on('pageerror',error=>errors.push(error.message))
  await page.goto('/research.html')
  await expect(page.getByRole('button',{name:'Backend ready'})).toBeVisible()
  await page.getByRole('button',{name:'Enter a new patient case'}).click()
  await page.getByLabel('Age').fill('59')
  await page.getByLabel('Chief complaints').fill('Chest pressure')
  await page.getByLabel('Symptoms',{exact:true}).fill('Shortness of breath on a brisk walk')
  await page.getByLabel('I confirm all details are synthetic.').check()
  await expect(page.getByLabel('Workflow profile')).toHaveCount(0)
  await page.getByRole('button',{name:'Check urgent warning signs'}).click()
  await expect(page.getByText('If these symptoms are happening now',{exact:false})).toBeVisible()
  await expect(page.getByText('Live assessment is currently unavailable.')).toBeVisible()
  expect(external).toEqual([])
  expect(errors).toEqual([])
})

test('manually submitted offline case produces an educational report and downloadable PDF',async({page})=>{
  await page.goto('/research.html')
  await expect(page.getByRole('button',{name:'Backend ready'})).toBeVisible()
  await page.getByRole('button',{name:'Enter a new patient case'}).click()
  await page.getByLabel('Age').fill('59')
  await page.getByLabel('Chief complaints').fill('Chest pressure when climbing stairs')
  await page.getByLabel('Symptoms',{exact:true}).fill('Shortness of breath during brisk walking')
  await page.getByLabel('Duration',{exact:true}).fill('Started yesterday')
  await page.getByLabel('I confirm all details are synthetic.').check()
  await page.getByRole('button',{name:'Run offline assessment'}).click()
  await expect(page.getByRole('heading',{name:'Medical assessment',exact:true})).toBeVisible()
  await expect(page.getByText('Prepared synthetic case assessment',{exact:false})).toBeVisible()
  await expect(page.getByText('If these symptoms are happening now',{exact:false})).toBeVisible()
  await expect(page.getByText('Research diagnostics',{exact:true})).toHaveCount(0)
  const result=page.waitForEvent('download')
  await page.getByRole('button',{name:'Download medical PDF'}).click()
  expect((await result).suggestedFilename()).toBe('medagentx-medical-assessment.pdf')
})

test('approved local patient action uses its own endpoint and no model controls',async({page})=>{
  await page.route('**/api/v1/capabilities',async route=>{
    const response=await route.fetch()
    await route.fulfill({response,json:{...await response.json(),local_patient_available:true}})
  })
  let submitted=false
  await page.route('**/api/v1/patient-assessments/local',async route=>{
    const body=route.request().postDataJSON()
    expect(body.synthetic).toBe(true)
    expect(body.chief_complaint).toBe('Fictional test complaint')
    expect(body).not.toHaveProperty('model')
    expect(body).not.toHaveProperty('retrieval')
    submitted=true
    await route.fulfill({status:403,json:{code:'local_case_not_authorized',message:'This synthetic case is not authorized.',request_id:'ui-test',details:[]}})
  })
  await page.goto('/research.html')
  await page.getByRole('button',{name:'Enter a new patient case'}).click()
  await page.getByLabel('Chief complaints').fill('Fictional test complaint')
  await page.getByLabel('I confirm all details are synthetic.').check()
  await expect(page.getByRole('button',{name:'Submit approved case to Gemini'})).toHaveCount(0)
  await page.getByRole('button',{name:'Run approved local assessment'}).click()
  await expect(page.getByRole('alert')).toHaveText('This operation is disabled by the server.')
  expect(submitted).toBe(true)
})
