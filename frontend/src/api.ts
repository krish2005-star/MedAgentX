import Ajv from 'ajv/dist/2020.js'
import spec from './openapi.json' with { type: 'json' }
import type {components} from './contracts'
export type Models = components['schemas']
const validator = new Ajv({strict:false, validateFormats:false})
validator.addSchema(spec, 'contract')
const validators = new Map<string, ReturnType<typeof validator.compile>>()
export function decode<K extends keyof Models>(name:K, data:unknown): Models[K] {
  let check = validators.get(name)
  if (!check) {
    check = validator.compile({$ref:`contract#/components/schemas/${name}`})
    validators.set(name, check)
  }
  if (!check(data)) throw new Error('The server returned an incompatible response.')
  return data as Models[K]
}
export const base = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')
const timeout = Number(import.meta.env.VITE_API_TIMEOUT_MS || 12000)
const messages:Record<number,string> = {403:'This operation is disabled by the server.',404:'This run expired, was deleted, or the server restarted.',409:'The run is still active or no report is available.',413:'The case exceeds server limits.',422:'Choose a supported case and configuration.',429:'The queue is full. Try again when a slot is available.',503:'A server resource is unavailable.'}
export class HttpError extends Error {
  constructor(public status:number) {super(messages[status] ?? 'The server could not complete this request.')}
}
async function request(path:string, init:RequestInit={}) {
  const limit = AbortSignal.timeout(Number.isFinite(timeout) && timeout > 0 ? timeout : 12000)
  let response:Response
  try {
    response = await fetch(base+path,{...init,cache:'no-store',signal:init.signal ? AbortSignal.any([init.signal,limit]) : limit})
  } catch {
    throw new Error('Could not reach MedAgentX. Check the local backend and try again.')
  }
  if (!response.ok) throw new HttpError(response.status)
  return response
}
function parse(raw:string):unknown {
  try {return JSON.parse(raw)} catch {throw new Error('The server returned invalid JSON.')}
}
async function get<K extends keyof Models>(path:string, name:K, signal?:AbortSignal) {
  return decode(name, parse(await (await request(path,{signal})).text()))
}
const runs='/api/v1/runs'
const path=(id:string)=>`${runs}/${encodeURIComponent(id)}`
export const api={
  history:async()=>{
    const data=parse(await (await request('/api/v1/history')).text())
    if(!Array.isArray(data))throw new Error('Invalid assessment history.')
    return data.map(row=>decode('ArchivedAssessment',row))
  },
  save:(id:string)=>request('/api/v1/history/'+encodeURIComponent(id),{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}),
  deleteSaved:(id:string)=>request('/api/v1/history/'+encodeURIComponent(id),{method:'DELETE'}),
  archivedMarkdown:async(id:string)=>(await request('/api/v1/history/'+encodeURIComponent(id)+'/markdown')).text(),
  ready:()=>get('/health/ready','Readiness'),
  capabilities:()=>get('/api/v1/capabilities','Capabilities'),
  samples:async()=> {
    const data:unknown=parse(await (await request('/api/v1/sample-cases')).text())
    if (!Array.isArray(data)) throw new Error('Invalid sample list.')
    return data.map(row=>decode('SampleCase',row))
  },
  patientSafety:async(data:Models['PatientIntake']):Promise<{urgent_warning:string|null}> =>
    (await request('/api/v1/patient-assessments/safety',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})).json(),
  submitOfflinePatient:async(data:Models['PatientIntake'],replay:boolean)=>decode('RunStatus',await
    (await request('/api/v1/patient-assessments/offline'+(replay?'?replay=true':''),
      {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})).json()),
  submitPatient:async(data:Models['PatientIntake'])=>decode('RunStatus',await
    (await request('/api/v1/patient-assessments',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})).json()),
  submitLocalPatient:async(data:Models['PatientIntake'])=>decode('RunStatus',await
    (await request('/api/v1/patient-assessments/local',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})).json()),
  patientReport:(id:string,signal?:AbortSignal)=>get(path(id)+'/patient-report','PatientReport',signal),
  patientPDF:async(id:string)=>(await request(path(id)+'/patient-report/pdf')).blob(),
  submit:async(data:Models['RunRequest'])=>decode('RunStatus',parse(await (await request(runs,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})).text())),
  status:(id:string,signal?:AbortSignal)=>get(path(id),'RunStatus',signal),
  report:(id:string,signal?:AbortSignal)=>get(path(id)+'/report','ClinicalReport',signal),
  jsonExport:async(id:string)=>{const raw=await (await request(path(id)+'/report')).text();decode('ClinicalReport',parse(raw));return raw},
  markdown:async(id:string)=>(await request(path(id)+'/report/markdown')).text(),
  remove:(id:string)=>request(path(id),{method:'DELETE'}),
}
export const terminal=(state:string)=>state==='completed'||state==='failed'
export const ratio=(part:number|undefined,total:number|undefined)=>total && part!==undefined ? `${(100*part/total).toFixed(0)}%`:'Unavailable'
export function safeUrl(value:unknown) {
  if(typeof value!=='string') return undefined
  try {const url=new URL(value); return ['https:','http:'].includes(url.protocol)&&!url.username&&!url.password?url.href:undefined} catch {return undefined}
}
