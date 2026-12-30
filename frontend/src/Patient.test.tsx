import {renderToStaticMarkup} from 'react-dom/server'
import {expect,it} from 'vitest'
import {PatientAssessment} from './Patient'

it('renders safety, facts, uncertainty, references and PDF without research diagnostics',()=>{
  const html=renderToStaticMarkup(<PatientAssessment onPDF={()=>{}} report={{
    assessed_at:'2026-12-15T07:00:00Z',
    facts:{Age:'59',Symptoms:'Breathlessness'},
    urgent_warning:'Seek urgent assessment.',
    assessment_status:'Assessment incomplete.',
    sections:{'Possible conditions':['A cause remains uncertain.'],'Missing information':['Duration was not provided.']},
    references:{'Reference for review':'https://www.example.org/reference'},
  }}/>)
  for(const text of ['Complete patient-provided information','Seek urgent assessment.','A cause remains uncertain.',
    'Duration was not provided.','Reference for review','Download medical PDF'])expect(html).toContain(text)
  for(const text of ['Research diagnostics','Token usage','Prompt hash'])expect(html).not.toContain(text)
})

it('shows the ordered unified report once and keeps urgent safety information prominent',()=>{
  const html=renderToStaticMarkup(<PatientAssessment onPDF={()=>{}} report={{
    report_id:'report-synthetic-01',assessed_at:'2026-12-15T07:00:00Z',facts:{Age:'59',Symptoms:'Fictional symptom',Allergies:'Seasonal allergies'},
    urgent_warning:'Seek emergency assessment now.',assessment_status:'This assessment is incomplete.',references:{'Reviewed background source':'https://example.org/source'},sections:{
      'Urgency and important safety concerns':['Seek emergency assessment now.'],
      'Overall integrated clinical assessment':['The available findings were combined into this assessment.'],
      'Possible medical conditions':['No validated possible-condition assessment is available.'],
      'Suggested medical specialty for clinician discussion':['The Planner selected Neurology for review. This is not a referral.'],
      'Further investigations and missing information':['Duration was not provided.'],
      'Recommended next steps':['Discuss with a qualified clinician.'],
      'Medical references and limitations':['Automated review does not establish clinical accuracy.'],
    },
  }}/>)
  for(const text of ['report-synthetic-01','Assessment date:','Urgency and important safety concerns',
    'Complete patient-provided information','Overall integrated clinical assessment','Possible medical conditions',
    'Suggested medical specialty for clinician discussion','This is not a referral.',
    'Further investigations and missing information','Recommended next steps','Medical references and limitations',
    'Reviewed background source','Seasonal allergies'])
    expect(html).toContain(text)
  expect(html.indexOf('Urgency and important safety concerns')).toBeLessThan(html.indexOf('Complete patient-provided information'))
  expect(html.indexOf('Complete patient-provided information')).toBeLessThan(html.indexOf('Overall integrated clinical assessment'))
  expect(html.match(/Medical references and limitations/g)).toHaveLength(1)
  expect(html).not.toContain('passthrough')
  expect(html).not.toContain('GeneralMedicine:')
  expect(html).not.toContain('Specialist assessments')
})

it('renders local medication labels with their general-information and no-safety-check limits',()=>{
  const html=renderToStaticMarkup(<PatientAssessment report={{
    assessed_at:'2026-12-30T00:00:00Z',facts:{Medications:'metformin 500 mg'},urgent_warning:null,
    assessment_status:'Assessment requires clinician review.',references:{'FDA label reference':'https://api.fda.gov/drug/label.json'},
    sections:{'Medication label information':[
      'This section summarizes general product-label text retrieved from the local snapshot.',
      'Do not start, stop, or change a medicine. Missing label information does not mean a medicine is safe.',
      'Local label information was found for metformin; references: FDA label reference.',
    ]},
  }}/>)
  for(const text of ['Medication label information','general product-label text','metformin',
    'Do not start, stop, or change a medicine','does not mean a medicine is safe','FDA label reference'])
    expect(html).toContain(text)
})

it('keeps technical execution stages out of the patient-facing report',()=>{
  const run={
    execution_mode:'local',
    configuration:{profile:'evidence-grounded',retrieval:'combined',consensus:'deterministic',critic:'deterministic'},
    workflow:{model_attempt_count:3,stages:{
      planner:{status:'success',attempt_count:1,retry_count:0},
      Pulmonology:{status:'success',attempt_count:1,retry_count:0},
      GeneralMedicine:{status:'success',attempt_count:1,retry_count:0},
      Neurology:{status:'skipped',attempt_count:0,retry_count:0},
    }},
  } as unknown as import('./api').Models['RunStatus']
  const clinicalReport={
    execution:{consensus_status:'complete'},critic:{structural_status:'passed'},
  } as unknown as import('./api').Models['ClinicalReport']
  const html=renderToStaticMarkup(<PatientAssessment onPDF={()=>{}} run={run} clinicalReport={clinicalReport} report={{
    assessed_at:'2026-12-15T07:00:00Z',facts:{},urgent_warning:null,assessment_status:'Available for review.',
    sections:{},references:{},
  }}/>)
  expect(html).not.toContain('Local workflow execution')
  expect(html).not.toContain('Local model invocations')
  expect(html).not.toContain('Pulmonology: local model')
  expect(html).not.toContain('Medical claims remain semantically unverified')
})
