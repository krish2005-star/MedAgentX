import {useState} from 'react'
import type {FormEvent} from 'react'
import {api,type Models} from './api'
import {FileDown, ShieldCheck} from 'lucide-react'

const details = [
  ['gender','Gender'], ['chief_complaint','Chief complaints'], ['symptoms','Symptoms'],
  ['duration','Duration'], ['severity','Severity'], ['progression','Progression'],
  ['conditions','Medical conditions'], ['medications','Medications'], ['allergies','Allergies'],
  ['vitals','Vital signs'], ['investigations','Investigation results'], ['additional','Additional clinical information'],
] as const

export function PatientIntake({available, localAvailable=false, active, onSubmit}:{
  available:boolean;localAvailable?:boolean;active:boolean;onSubmit:(run:Models['RunStatus'], warning:string|null)=>void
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
      if (action==='local'&&localAvailable) onSubmit(await api.submitLocalPatient(intake),result.urgent_warning)
    } catch(error) {
      setError((error as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return <><h1>New patient assessment</h1><p>Use a fictional case. Leave unknown details blank.</p>
    <p className="notice">For possible emergency symptoms, seek emergency help immediately. Do not wait for this assessment.</p>
    <p className="muted">Offline assessment is available. {available?'A separately approved live assessment is also available.':'Live assessment is currently unavailable.'}</p>
    {localAvailable&&<p className="muted">A separately approved local model assessment is available for the authorized synthetic case.</p>}
    <form className="card form patient-intake" onSubmit={submit}>
      <section className="intake-section">
        <div className="intake-heading"><h2>Case details</h2><p className="muted">Basic demographic information and the presenting concern.</p></div>
        <div className="intake-grid demographic-grid">
          <label>Age<input type="number" min="0" max="125" step="1" value={values.age??''}
            onChange={event=>setValues({...values,age:event.target.value})}/></label>
          {details.slice(0,3).map(([key,label])=><label key={key}>{label}<textarea rows={2} maxLength={1024}
            value={values[key]??''} onChange={event=>setValues({...values,[key]:event.target.value})}/></label>)}
        </div>
      </section>
      {[
        {title:'Symptom timeline',note:'When the symptoms started and how they have changed.',fields:details.slice(3,6)},
        {title:'Medical context',note:'Background information, medications and allergies.',fields:details.slice(6,9)},
        {title:'Observations and investigations',note:'Enter available measurements, test results or other relevant facts.',fields:details.slice(9)},
      ].map(group=><section className="intake-section" key={group.title}><div className="intake-heading"><h2>{group.title}</h2><p className="muted">{group.note}</p></div>
        <div className="intake-grid">{group.fields.map(([key,label])=><label key={key}>{label}<textarea rows={2} maxLength={1024}
          value={values[key]??''} onChange={event=>setValues({...values,[key]:event.target.value})}/></label>)}</div>
      </section>)}
      <section className="intake-section patient-safety"><div className="intake-heading"><h2><ShieldCheck size={21}/> Safety screening</h2></div>
      <label>Are emergency warning signs present?
        <small>Examples include chest pain with trouble breathing, severe difficulty breathing, or sudden face drooping or trouble speaking.</small>
        <select value={warningSigns} onChange={event=>setWarningSigns(event.target.value)}>
          <option value="">Unknown</option><option value="yes">Yes</option><option value="no">No</option>
        </select>
      </label>
      {(warning||warningSigns==='yes')&&<div className="danger" role="alert">
        {warning??'If these symptoms are happening now, seek emergency medical help. Do not wait for this assessment.'}
      </div>}
      </section>
      {error&&<p role="alert" className="danger">{error}</p>}
      <section className="intake-section submission-panel"><div className="intake-heading"><h2>Review and run assessment</h2></div>
      <label className="check"><input type="checkbox" checked={confirmed}
        onChange={event=>setConfirmed(event.target.checked)}/> I confirm all details are synthetic.</label>
      <label className="check"><input type="checkbox" checked={replay}
        onChange={event=>setReplay(event.target.checked)}/> Replay an archived response for an exact matching case</label>
      <fieldset className="toolbar" disabled={busy||active||!confirmed||!(values.chief_complaint?.trim()||values.symptoms?.trim())}>
        <button className="primary" value="offline">{busy?'Checking…':'Run offline assessment'}</button>
        <button value="safety">Check urgent warning signs</button>
        {available&&<button value="live">Submit approved case to Gemini</button>}
        {localAvailable&&<button value="local">Run approved local assessment</button>}
      </fieldset>
      {available&&<p>The Gemini action shares the approved synthetic case and evidence context with Google.</p>}
      </section>
    </form>
  </>
}

export function PatientAssessment({report,onPDF,run,clinicalReport}:{
  report:Models['PatientReport'];onPDF:()=>void;run?:Models['RunStatus'];clinicalReport?:Models['ClinicalReport']
}) {
  return <article className="card patient-report">
    <div className="section-heading report-heading"><h2>Medical assessment</h2><button className="primary" onClick={onPDF}><FileDown size={18}/>Download medical PDF</button></div>
    <p>Synthetic case · {new Date(report.assessed_at).toLocaleDateString(undefined,{timeZone:'UTC'})}</p>
    {report.notice&&<p className="notice">{report.notice}</p>}
    {run?.execution_mode==='local'&&<section><h3>Local workflow execution</h3>
      <p>Profile: {run.configuration.profile??'Custom'}</p>
      <p>Local model invocations: {run.workflow?.model_attempt_count??'Pending'}</p>
      {run.workflow&&<ul>{Object.entries(run.workflow.stages)
        .filter(([,stage])=>stage.attempt_count>0)
        .map(([name,stage])=><li key={name}>{name}: local model · {stage.status} ({stage.attempt_count} invocation{stage.attempt_count===1?'':'s'})</li>)}</ul>}
      {run.configuration.consensus==='deterministic'&&<p>Consensus: deterministic aggregation · {clinicalReport?.execution.consensus_status??'Awaiting report'}</p>}
      {run.configuration.critic==='deterministic'&&<p>Critic: structural and provenance checks · {clinicalReport?.critic.structural_status??'Awaiting report'}. Medical claims remain semantically unverified.</p>}
    </section>}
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
