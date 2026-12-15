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
