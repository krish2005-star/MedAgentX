import {useState} from 'react'
import {ArrowRight, GitBranch, Activity, CheckCircle2, Clock, AlertCircle} from 'lucide-react'
import type {Models} from './api'

export const intakeFields=['Age and demographics','Chief complaint','Symptoms','Duration and severity','Medical history','Medications','Allergies','Vital signs','Additional context'] as const
export function caseText(fields:Record<string,string>, unknown:string[]) {
  return intakeFields.flatMap(field=>unknown.includes(field)?[`${field}: Unknown`]:fields[field]?.trim()?[`${field}: ${fields[field].trim()}`]:[]).join('\n')
}
export function executionLabel(run:Models['RunStatus'],report?:Models['ClinicalReport']) {
  const model=report?.reproducibility.model_settings?.planner_model
  if(run.execution_mode==='local')return 'Local model generation'
  if(run.execution_mode==='live')return 'Gemini generation'
  if(model==='offline-historical-replay')return 'Historical response replay'
  if(model==='offline-prepared-assessment')return 'Prepared synthetic case assessment'
  if(run.workflow?.model_attempt_count===0&&report?.source==='execution_only')return 'Limited deterministic report'
  return 'Mock demonstration'
}

export function WorkflowTrace({run,report}:{run:Models['RunStatus'];report?:Models['ClinicalReport']}) {
  const [active,setActive]=useState('')
  const stages=Object.entries(run.workflow?.stages??{})
  const stage=stages.find(([key])=>key===active)
  return <section className="card recorded-workflow"><div className="section-heading"><div><h2>Agent workflow</h2><p className="muted">Recorded agent outcomes, not simulated progress.</p></div><span className="state-tag">{run.state}</span></div>
    <p className="pill">{executionLabel(run,report)}</p>
    {report?.planner&&<p><strong>Routing rationale:</strong> {report.planner.routing_rationale}</p>}
    {stages.length?<><div className="stage-track" aria-label="Recorded workflow stages">{stages.map(([key,entry])=><button key={key} aria-pressed={active===key} onClick={()=>setActive(key)}><span className="stage-symbol" data-status={entry.status}>{entry.status==='success'?<CheckCircle2 size={20}/>:entry.status==='failed'?<AlertCircle size={20}/>:entry.status==='skipped'?<Clock size={20}/>:<Activity size={20}/>}</span><span className="stage-name">{key}<small>{entry.status} · {entry.attempt_count} attempts</small></span><GitBranch size={16} className="stage-link"/></button>)}</div>
    {stage&&<p role="status">{stage[0]} · {stage[1].status} · {stage[1].attempt_count} attempts · {stage[1].retry_count} retries {stage[1].reason&&`· ${stage[1].reason}`}</p>}</>:<p>Recorded stage outcomes become available when the backend returns them. Job state: {run.state}.</p>}
    {report&&!report.validation_errors.length&&<div className="processing-summary">
      <div><strong>Consensus</strong><p>{report.execution.consensus_mode} · {report.execution.consensus_status}</p>{report.execution.consensus_mode==='deterministic'&&<small>Deterministic aggregation · no model call</small>}</div>
      <div><strong>Critic</strong><p>{report.execution.critic_mode} · {report.execution.critic_status}</p>{report.execution.critic_mode==='deterministic'&&<small>Structural/provenance checks · {report.critic.structural_status} · no semantic verification</small>}</div>
    </div>}
    {report&&!report.validation_errors.length&&<details><summary>Specialist retrieval and assignment</summary><ul>{report.specialists.filter(role=>role.selected).map(role=><li key={role.specialist}><strong>{role.specialist}</strong> · {role.assigned_tasks?.join('; ')} · {Object.entries(role.evidence_status).map(([key,value])=>`${key}: ${value}`).join(', ')}</li>)}</ul></details>}
  </section>
}

export function RelationshipExplorer({report,select}:{report:Models['ClinicalReport'];select:(id:string)=>void}) {
  const [node,setNode]=useState('')
  const edges=Object.values(report.evidence).filter(row=>row.modality==='graph').map(row=>{
    const source=row.source.source_node as {name?:string;namespace?:string;native_id?:string;key?:string}|undefined
    const target=row.source.target_node as typeof source
    return {id:row.evidence_id,source:source?.name??'Unavailable',target:target?.name??'Unavailable',
      from:source?.key??row.evidence_id+'-source',to:target?.key??row.evidence_id+'-target',relation:String(row.source.relation??'Unavailable')}
  })
  const nodes=new Map(edges.flatMap(e=>[[e.from,e.source],[e.to,e.target]] as [string,string][]))
  return edges.length?<section className="card"><h3>PrimeKG neighborhood</h3>
    <label>Filter by graph entity<select value={node} onChange={e=>setNode(e.target.value)}><option value="">All entities</option>{[...nodes].map(([id,name])=><option key={id} value={id}>{name}</option>)}</select></label>
    {edges.filter(e=>!node||e.from===node||e.to===node).map(e=><button className="graph-edge" key={e.id} onClick={()=>select(e.id)}><span>{e.source}</span><ArrowRight aria-hidden size={18}/><span>{e.target}</span><small>{e.relation}</small></button>)}
  </section>:null
}

export function AgreementMatrix({report:r}:{report:Models['ClinicalReport']}) {
  const roles=r.consensus?.specialists??[]
  if (roles.length<2)return <p>Pairwise comparison requires at least two participating specialists.</p>
  return <table className="matrix"><caption>Recorded agreement and disagreements by specialist pair</caption><thead><tr><th scope="col">Specialist</th>{roles.map(role=><th key={role} scope="col">{role}</th>)}</tr></thead><tbody>{roles.map(a=><tr key={a}><th scope="row">{a}</th>{roles.map(b=>{
    const agrees=(r.consensus?.agreement_ids??[]).map(id=>r.items[id]).filter(item=>item?.contributions.some(c=>c.specialist===a)&&item.contributions.some(c=>c.specialist===b))
    const disputes=Object.values(r.issues).filter(issue=>['explicit_contradiction','risk_difference','potential_disagreement','uncertain_risk'].includes(issue.kind)&&issue.specialists.includes(a)&&issue.specialists.includes(b))
    return <td key={b}>{a===b?'—':!agrees.length&&!disputes.length?'None recorded':<details><summary>{agrees.length} shared · {disputes.length} issues</summary>{agrees.map(item=><p key={item.id}>{item.text}</p>)}{disputes.map(issue=><p key={issue.id}>{issue.kind.replaceAll('_',' ')}{(r.safety.unresolved_issue_ids??[]).includes(issue.id)?' · unresolved':''}</p>)}</details>}</td>
  })}</tr>)}</tbody></table>
}
