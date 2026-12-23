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
  for(const text of ['Patient-reported information','Seek urgent assessment.','A cause remains uncertain.',
    'Duration was not provided.','Reference for review','Download medical PDF'])expect(html).toContain(text)
  for(const text of ['Research diagnostics','Token usage','Prompt hash'])expect(html).not.toContain(text)
})

it('labels the recorded approved local model stages and deterministic review',()=>{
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
  for(const text of ['evidence-grounded','Local model invocations: 3','Pulmonology: local model',
    'Consensus: deterministic aggregation','Critic: structural and provenance checks',
    'Medical claims remain semantically unverified'])expect(html).toContain(text)
  expect(html).not.toContain('Neurology: local model')
})
