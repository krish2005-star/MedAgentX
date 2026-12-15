import {useState} from 'react'
import {ArrowRight, GitBranch} from 'lucide-react'
import type {Models} from './api'

export const intakeFields=['Age and demographics','Chief complaint','Symptoms','Duration and severity','Medical history','Medications','Allergies','Vital signs','Additional context'] as const
export function caseText(fields:Record<string,string>, unknown:string[]) {
  return intakeFields.flatMap(field=>unknown.includes(field)?[`${field}: Unknown`]:fields[field]?.trim()?[`${field}: ${fields[field].trim()}`]:[]).join('\n')
}
export function WorkflowTrace({run,report}:{run:Models['RunStatus'];report?:Models['ClinicalReport']}) {
  const [active,setActive]=useState('')
  const stages=Object.entries(run.workflow?.stages??{})
  const stage=stages.find(([key])=>key===active)
  return <section className="card"><h2>Agent workflow</h2>
    {report?.planner&&<p><strong>Routing rationale:</strong> {report.planner.routing_rationale}</p>}
    {stages.length?<><div className="stage-track" aria-label="Recorded workflow stages">{stages.map(([key,entry])=><button key={key} aria-pressed={active===key} onClick={()=>setActive(key)}><GitBranch size={16}/>{key}<span>{entry.status}</span></button>)}</div>
    {stage&&<p role="status">{stage[0]} · {stage[1].status} · {stage[1].attempt_count} attempts · {stage[1].retry_count} retries {stage[1].reason&&`· ${stage[1].reason}`}</p>}</>:<p>Recorded stage outcomes become available when the backend returns them. Job state: {run.state}.</p>}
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
