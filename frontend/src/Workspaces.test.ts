import {expect,it} from 'vitest'
import {caseText} from './Workspaces'

it('keeps explicit unknowns distinct from omitted and known values',()=>{
  expect(caseText({'Chief complaint':'  Synthetic symptom  ','Medications':'do not send'},['Medications']))
    .toBe('Chief complaint: Synthetic symptom\nMedications: Unknown')
})
