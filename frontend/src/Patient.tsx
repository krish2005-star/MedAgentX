import {useState} from 'react'
import type {FormEvent} from 'react'
import {api,type Models} from './api'

const details = [
  ['gender','Gender'], ['chief_complaint','Chief complaints'], ['symptoms','Symptoms'],
  ['duration','Duration'], ['severity','Severity'], ['progression','Progression'],
  ['conditions','Medical conditions'], ['medications','Medications'], ['allergies','Allergies'],
  ['vitals','Vital signs'], ['investigations','Investigation results'], ['additional','Additional clinical information'],
] as const

export function PatientIntake({available, active, onSubmit}:{
  available:boolean;active:boolean;onSubmit:(run:Models['RunStatus'], warning:string|null)=>void
}) {
  const [values,setValues]=useState<Record<string,string>>({})
  const [confirmed,setConfirmed]=useState(false)
  const [replay,setReplay]=useState(false)
  const [warningSigns,setWarningSigns]=useState('')
  const [warning,setWarning]=useState<string|null>(null)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  async function submit(event:FormEvent) {
    event.preventDefault()
    if (busy || active || !confirmed) return
    const action=(event.nativeEvent as SubmitEvent).submitter?.getAttribute('value')??'offline'
    setBusy(true)
    setError('')
    try {
      const fields=Object.fromEntries(Object.entries(values).filter(([key,value])=>key!=='age' && value.trim()))
      const intake:Models['PatientIntake']={...fields,age:values.age ? Number(values.age):null,
        synthetic:confirmed,warning_signs:warningSigns ? warningSigns==='yes':null}
      const result=await api.patientSafety(intake)
      setWarning(result.urgent_warning)
      if (action==='offline') onSubmit(await api.submitOfflinePatient(intake,replay),result.urgent_warning)
      if (action==='live'&&available) onSubmit(await api.submitPatient(intake),result.urgent_warning)
    } catch(error) {
      setError((error as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return <><h1>New patient assessment</h1><p>Use a fictional case. Leave unknown details blank.</p>
    <p className="notice">For possible emergency symptoms, seek emergency help immediately. Do not wait for this assessment.</p>
    <p className="muted">Offline assessment is available. {available?'A separately approved live assessment is also available.':'Live assessment is currently unavailable.'}</p>
    <form className="card form" onSubmit={submit}>
      <div className="intake-grid">
        <label>Age<input type="number" min="0" max="125" step="1" value={values.age??''}
          onChange={event=>setValues({...values,age:event.target.value})}/></label>
        {details.map(([key,label])=><label key={key}>{label}<textarea rows={2} maxLength={1024}
          value={values[key]??''} onChange={event=>setValues({...values,[key]:event.target.value})}/></label>)}
      </div>
      <label>Are emergency warning signs present?
        <small>Examples include chest pain with trouble breathing, severe difficulty breathing, or sudden face drooping or trouble speaking.</small>
        <select value={warningSigns} onChange={event=>setWarningSigns(event.target.value)}>
          <option value="">Unknown</option><option value="yes">Yes</option><option value="no">No</option>
        </select>
      </label>
      {(warning||warningSigns==='yes')&&<div className="danger" role="alert">
        {warning??'If these symptoms are happening now, seek emergency medical help. Do not wait for this assessment.'}
      </div>}
      {error&&<p role="alert">{error}</p>}
      <label className="check"><input type="checkbox" checked={confirmed}
        onChange={event=>setConfirmed(event.target.checked)}/> I confirm all details are synthetic.</label>
      <label className="check"><input type="checkbox" checked={replay}
        onChange={event=>setReplay(event.target.checked)}/> Replay an archived response for an exact matching case</label>
      <fieldset className="toolbar" disabled={busy||active||!confirmed||!(values.chief_complaint?.trim()||values.symptoms?.trim())}>
        <button className="primary" value="offline">{busy?'Checking…':'Run offline assessment'}</button>
        <button value="safety">Check urgent warning signs</button>
        {available&&<button value="live">Submit approved case to Gemini</button>}
      </fieldset>
      {available&&<p>The Gemini action shares the approved synthetic case and evidence context with Google.</p>}
    </form>
  </>
}

export function PatientAssessment({report,onPDF}:{report:Models['PatientReport'];onPDF:()=>void}) {
  return <article className="card patient-report">
    <div className="toolbar"><h2>Medical assessment</h2><button onClick={onPDF}>Download medical PDF</button></div>
    <p>Synthetic case · {new Date(report.assessed_at).toLocaleDateString(undefined,{timeZone:'UTC'})}</p>
    {report.notice&&<p className="notice">{report.notice}</p>}
    {report.urgent_warning&&<div className="danger" role="alert"><strong>Urgency and safety</strong><p>{report.urgent_warning}</p></div>}
    <p>{report.assessment_status}</p>
    <section><h3>Patient-reported information</h3>
      <dl>{Object.entries(report.facts).map(([name,value])=><div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
    </section>
    {Object.entries(report.sections).map(([name,values])=><details key={name}
      open={name==='Clinical summary'||name==='Consolidated assessment'||name==='Limitations'}>
      <summary>{name}{name==='Possible conditions'?' (differential diagnosis)':''}</summary>
      {values.length ? values.map((value,index)=><p key={index}>{value}</p>):<p>No information available.</p>}
    </details>)}
    <details><summary>Medical references</summary>
      {Object.entries(report.references).length ? <ul>{Object.entries(report.references).map(([title,url])=>
        <li key={title}><a href={url} target="_blank" rel="noreferrer">{title}</a></li>)}</ul>
        :<p>No supporting reference is available for this assessment.</p>}
    </details>
  </article>
}
