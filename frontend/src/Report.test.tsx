import {renderToStaticMarkup} from 'react-dom/server'
import {expect,it} from 'vitest'
import {decode} from './api'
import {Report} from './Report'
import fixture from './fixtures/report.json'
import completed from './fixtures/completed-run.json'
const report=decode('ClinicalReport',fixture)
const run=decode('RunStatus',completed)
it('preserves the reported HIGH concern and clinical review notice',()=>{
  const html=renderToStaticMarkup(<Report report={report} run={run}/>)
  expect(html).toContain('HIGH · Cardiology')
  expect(html).toContain('Qualified clinical review')
  expect(html).toContain('Mock demonstration')
})
it('withholds clinical sections on report validation failure',()=>{
  const html=renderToStaticMarkup(<Report report={{...report,validation_status:'failed',source:'execution_only'}} run={run}/>)
  expect(html).toContain('Execution details')
  expect(html).not.toContain('HIGH · Cardiology')
  expect(html).not.toContain('Active hypotheses')
})

it('opens research diagnostics with the same report identity',()=>{
  const html=renderToStaticMarkup(<Report report={report} run={run} initialView="research"/>)
  expect(html).toContain('Research diagnostics')
  expect(html).toContain(report.report_id)
  expect(html).toContain(report.content_sha256)
})

it('distinguishes prepared and replayed assessments from local generation',()=>{
  for(const [model,label] of [['offline-prepared-assessment','Prepared synthetic case assessment'],
    ['offline-historical-replay','Historical response replay']]){
    const html=renderToStaticMarkup(<Report report={{...report,reproducibility:{...report.reproducibility,
      model_settings:{...report.reproducibility.model_settings,planner_model:model}}}} run={run}/>)
    expect(html).toContain(label)
    expect(html).not.toContain('Local model generation')
  }
})

it('makes an empty differential explicit for a validated report',()=>{
  const html=renderToStaticMarkup(<Report report={{...report,hypothesis_ids:[]}} run={run}/>)
  expect(html).toContain('No validated differential assessment is available.')
})
