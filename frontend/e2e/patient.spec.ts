import {expect,test} from '@playwright/test'

test('new patient intake offers local safety guidance without workflow configuration',async({page})=>{
  const external:string[]=[]
  const errors:string[]=[]
  page.on('request',request=>{
    if(new URL(request.url()).hostname!=='127.0.0.1')external.push(request.url())
  })
  page.on('pageerror',error=>errors.push(error.message))
  await page.goto('/')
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
  await page.goto('/')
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
