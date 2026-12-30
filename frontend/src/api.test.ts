import {describe,it,expect,vi} from 'vitest'
import {api,decode,ratio,safeUrl,terminal} from './api'
import {isPortalAssessmentTerminal,portalAssessmentTerminalStates} from './portal-status'
import report from './fixtures/report.json'
import capabilities from './fixtures/capabilities.json'
describe('API contract',()=>{
  it('validates generated Phase 7 responses',()=>{
    expect(decode('ClinicalReport',report).schema_version).toBe('1.0')
    expect(decode('Capabilities',capabilities).profiles).toHaveLength(3)
  })
  it('rejects incomplete and incompatible reports',()=>{
    expect(()=>decode('ClinicalReport',{schema_version:'1.0'})).toThrow()
    expect(()=>decode('ClinicalReport',{...report,schema_version:'2.0'})).toThrow()
  })
  it('keeps unknown coverage and terminal states distinct',()=>{
    expect(ratio(0,0)).toBe('Unavailable')
    expect(ratio(3,10)).toBe('30%')
    expect(terminal('running')).toBe(false)
    expect(terminal('completed')).toBe(true)
  })
  it('recognizes terminal portal assessment report states without ending pending work',()=>{
    for(const state of portalAssessmentTerminalStates)
      expect(isPortalAssessmentTerminal(state),state).toBe(true)
    for(const state of ['pending','running','queued','unknown'])
      expect(isPortalAssessmentTerminal(state),state).toBe(false)
    expect(terminal('failed_upstream')).toBe(false)
  })
  it('filters unsafe links',()=>{
    expect(safeUrl('javascript:alert(1)')).toBeUndefined()
    expect(safeUrl('https://user:password@example.test')).toBeUndefined()
    expect(safeUrl('https://example.test')).toBe('https://example.test/')
  })
  it('sanitizes submission errors without retrying',async()=>{
    const fetch=vi.fn().mockResolvedValue(new Response('private provider detail',{status:429}))
    vi.stubGlobal('fetch',fetch)
    try {
      await expect(api.submit({execution_mode:'mock',sample_case_id:'case_002'})).rejects.toThrow('The queue is full.')
      expect(fetch).toHaveBeenCalledTimes(1)
    }finally{vi.unstubAllGlobals()}
  })
})
