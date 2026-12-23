import {useState} from 'react'
import type {ReactNode} from 'react'
import {ArrowRight, ExternalLink, FileDown} from 'lucide-react'
import {AgreementMatrix,RelationshipExplorer,executionLabel} from './Workspaces'
import {api, ratio, safeUrl, type Models} from './api'
const tabs=['Overview','Specialists','Evidence','Consensus','Critic','Diagnostics'] as const
type Tab=typeof tabs[number]
function display(value:unknown):ReactNode {
  if (value==null || value==='') return <span className="muted">Unavailable</span>
  if (Array.isArray(value)) return value.length?<ul>{value.map((entry,i)=><li key={i}>{display(entry)}</li>)}</ul>:<span className="muted">None recorded</span>
  if (typeof value==='object') return <Fields data={value}/>
  return typeof value==='boolean' ? value?'Yes':'No': String(value)
}
function Fields({data}:{data:object}) {return <dl>{Object.entries(data).map(([key,value])=><div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{display(value)}</dd></div>)}</dl>}
function Card({title,children}:{title:string;children:ReactNode}) {return <section className="card"><h3>{title}</h3>{children}</section>}
function download(data:string,extension:string, type:string) {
  const url=URL.createObjectURL(new Blob([data],{type}))
  const link=document.createElement('a')
  link.href=url; link.download='medagentx-report.'+extension; link.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
export function Report({report:r,run,initialView='clinical',archived=false}:{report:Models['ClinicalReport'];run:Models['RunStatus'];initialView?:'clinical'|'research'|'evidence';archived?:boolean}) {
  const graphDataset=(r.reproducibility.artifacts?.graph as {provenance?:{dataset?:{name?:unknown}}}|undefined)
    ?.provenance?.dataset?.name
  const graphLabel=typeof graphDataset==='string'&&graphDataset.trim()?graphDataset:'Knowledge graph'
  const [tab,setTab]=useState<Tab>(initialView==='research'?'Diagnostics':initialView==='evidence'?'Evidence':'Overview')
  const [focus,setFocus]=useState('')
  const [error,setError]=useState('')
  const [exporting,setExporting]=useState(false)
  const withheld=r.validation_status==='failed'||r.source==='execution_only'
  const coverage: Partial<Models["Coverage"]>=r.critic.coverage??{}
  const insufficient=coverage.verdict_counts?.insufficient??0
  const refs=(ids:string[], target:Tab)=>ids.map(id=><button className="link" key={id} onClick={()=>{setFocus(id);setTab(target)}}>{r.claims[id]?.original.text ?? id}</button>)
  async function exportReport(kind:'json'|'md') {
    setError('');setExporting(true)
    try {
      const data=kind==='json'?(archived?JSON.stringify(r,null,2):await api.jsonExport(run.run_id)):(archived?await api.archivedMarkdown(run.run_id):await api.markdown(run.run_id))
      download(data,kind,kind==='json'?'application/json':'text/markdown')
    } catch(e) {setError(e instanceof Error?e.message:'Export failed.')} finally {setExporting(false)}
  }
  const localStages=r.reproducibility.model_settings?.local_stages as Record<string,{
    status:string;reason:string|null;differential_status?:string|null;
    attempts:{dispatched?:boolean|null;response_returned?:boolean;output_validated?:boolean}[]
  }>|undefined
  const diagnostics={configuration:run.configuration,api_version:run.api_version,run_id:run.run_id,report_id:r.report_id,schema_version:r.schema_version,content_sha256:r.content_sha256,queue_wait_seconds:run.queue_wait_seconds,workflow:run.workflow,reproducibility:r.reproducibility}
  return <div className="report">
    <div className="toolbar report-actions"><span className="pill">{executionLabel(run,r)} · Report assembly {r.status}</span><button disabled={exporting} onClick={()=>void exportReport('json')}><FileDown size={16}/> JSON</button><button disabled={exporting} onClick={()=>void exportReport('md')}><FileDown size={16}/> Markdown</button></div>
    {error&&<p role="alert">{error}</p>}
    <p className="notice">{r.clinical_review_notice}</p><button className="no-print" onClick={()=>{setTab('Overview');window.setTimeout(()=>window.print(),100)}}>Print clinical summary</button>
    {!withheld&&Boolean(insufficient)&&<p className="notice">Evidence was insufficient for {insufficient} reviewed {insufficient===1?'claim':'claims'}. Verification coverage describes which claims were checked.</p>}
    {!withheld&&Object.entries(r.safety.high_risk_concerns??{}).map(([role,concern])=><p key={role} className="danger"><strong>HIGH · {role}</strong> {concern}</p>)}
    <nav aria-label="Report sections" className="tabs">{(withheld?(['Overview','Diagnostics'] as const):tabs).map(name=><button key={name} aria-pressed={tab===name} onClick={()=>{setTab(name);setFocus('')}}>{name}</button>)}</nav>
    {tab==='Overview'&&!withheld&&<div className="report-metrics">
      <div className="status-tile"><div><p>Evidence records</p><strong>{Object.keys(r.evidence).length}</strong><small>Available in this report</small></div></div>
      <div className="status-tile"><div><p>Claims checked</p><strong>{coverage.checked??'Unavailable'} / {coverage.selected??'Unavailable'}</strong><small>{r.critic.semantic_performed?"Selected review scope":"Semantic review not performed"}</small></div></div>
      <div className="status-tile"><div><p>Refinement reverified</p><strong>{coverage.reverified??'Unavailable'}</strong><small>Recorded dispositions</small></div></div>
      </div>}
    {tab==='Overview'&&<div className="cards report-overview">
      <Card title="Report summary"><Fields data={{case_id:r.case.case_id, report_id:r.report_id, schema:r.schema_version, execution_mode:run.execution_mode, validation:r.validation_status, source:r.source, workflow:r.execution.workflow_status, validation_errors:r.validation_errors}}/></Card>
      {withheld?<Card title="Execution details"><Fields data={r.execution}/></Card>:<>
        <Card title="Case and routing"><p>{r.case.original_text}</p>{r.case.planner_summary&&<p><strong>Planner summary:</strong> {r.case.planner_summary}</p>}<h4>Selected specialists</h4><p>{r.specialists.filter(role=>role.selected).map(role=>role.specialist).join(", ")||"None recorded"}</p>{r.planner&&<Fields data={r.planner}/>}</Card>
        <Card title="Reported concerns"><Fields data={{highest:r.safety.highest_reported_concern,specialist_risks:r.safety.reported_risks}}/><h4>Minority hypotheses</h4>{(r.safety.minority_item_ids??[]).map(id=><p key={id}>{r.items[id]?.text ?? id}</p>)}</Card>
        <Card title="Active hypotheses">{r.hypothesis_ids.length?refs(r.hypothesis_ids,'Critic'):<p className="notice">No validated differential assessment is available.</p>}<h4>Findings and missing information</h4>{Object.values(r.items).filter(item=>['finding','missing','missing_information','specialist_finding'].includes(item.kind)).map(item=><p key={item.id}>{item.text}</p>)}</Card>
        <Card title="Unresolved issues">{(r.safety.unresolved_issue_ids??[]).map(id=><Fields key={id} data={r.issues[id]??{id}}/>)}</Card>
        <Card title="Evidence and verification"><Fields data={{modalities:r.reproducibility.enabled_modalities,checked_claims:coverage.checked,eligible_claims:coverage.eligible,unchecked_claims:coverage.unchecked}}/></Card>
      </>}
      <Card title="Limitations">{display(r.limitations)}</Card>
    </div>}
    {!withheld&&tab==='Specialists'&&<div className="cards report-specialists">{r.specialists.map(s=><Card key={s.specialist} title={s.specialist}><Fields data={s}/></Card>)}</div>}
    {!withheld&&tab==='Evidence'&&<div className="cards evidence-layout"><RelationshipExplorer report={r} select={setFocus}/>
      {!Object.keys(r.evidence).length&&<p>No evidence records available for this run.</p>}
      {Object.values(r.evidence).filter(e=>!focus||focus===e.evidence_id).map(e=>{
        const source=e.source??{}, url=safeUrl(source.url)
        const left=source.source_node as {name?:string;native_id?:string}|undefined
        const right=source.target_node as {name?:string;native_id?:string}|undefined
        return <Card key={e.evidence_id} title={e.modality==='graph'?'Directed graph association':String(source.title??'Text evidence')}>
          <code>{e.evidence_id}</code>
          {e.modality==='graph'?<><p className="muted">{graphLabel}</p><div className="edge"><strong>{left?.name}</strong><ArrowRight aria-hidden/><strong>{right?.name}</strong></div><table><thead><tr><th>Source</th><th>Relation</th><th>Target</th></tr></thead><tbody><tr><td>{left?.name} {left?.native_id}</td><td>{String(source.relation??'Unavailable')}</td><td>{right?.name} {right?.native_id}</td></tr></tbody></table></>:<p>{e.excerpt??'Excerpt unavailable.'}</p>}
          {url&&<a href={url} target="_blank" rel="noreferrer">Source <ExternalLink size={14}/></a>}
          <details><summary>Provenance and retrieval context</summary><Fields data={{source,origins:e.origins}}/></details>
          <h4>Specialist citations</h4>{e.specialist_claim_ids?.length?refs(e.specialist_claim_ids,'Critic'):<p className="muted">Retrieved reference; no specialist citation recorded.</p>}
          <h4>Provisional support</h4>{refs(e.supporting_claim_ids??[],'Critic')}
          <h4>Provisional opposition</h4>{refs(e.opposing_claim_ids??[],'Critic')}
        </Card>
      })}{focus&&<button onClick={()=>setFocus('')}>Show all evidence</button>}
    </div>}
    {!withheld&&tab==='Consensus'&&<div className="cards consensus-layout"><Card title="Consensus and debate">{r.consensus?<><Fields data={r.consensus}/><h4>Agreement and complementary items</h4>{[...r.consensus.agreement_ids,...r.consensus.complementary_ids].map(id=><p key={id}>{r.items[id]?.text??id}</p>)}</>:<p>Consensus {r.execution.consensus_status}.</p>}</Card><Card title="Specialist agreement and disagreement"><AgreementMatrix report={r}/></Card><Card title="Recorded issues">{Object.entries(r.issues).map(([id,issue])=><section key={id}><strong>{(r.safety.unresolved_issue_ids??[]).includes(id)?'Unresolved':'Recorded'}</strong><Fields data={issue}/></section>)}</Card></div>}
    {!withheld&&tab==='Critic'&&<>
      <div className="cards"><Card title="Verification coverage"><p>Coverage measures claim processing. Clinical accuracy requires independent evaluation.</p><Fields data={{selected_of_eligible:ratio(coverage.selected,coverage.eligible), checked_of_eligible:ratio(coverage.checked,coverage.eligible),checked_of_selected:ratio(coverage.checked,coverage.selected),reverified_of_dispositions:ratio(coverage.reverified,coverage.dispositions),...coverage}}/></Card><Card title="Critic execution"><p>{r.execution.critic_mode} · {r.execution.critic_status}</p>{!r.critic.semantic_performed&&<p className="notice">No semantic verification was performed. Unchecked claims remain uncertain.</p>}<Fields data={r.critic}/></Card></div>
      {focus&&<button onClick={()=>setFocus('')}>Show all claims</button>}
      <h3>Claim and refinement audit</h3>
      {Object.entries(r.claims).filter(([id])=>!focus||focus===id).map(([id,c])=><details className="card claim-audit" key={id} open={focus===id||undefined}><summary>{c.original.text} · {c.active?(c.finding?.verdict??'Unchecked'):'Withdrawn'}</summary>{c.edit&&<div className="comparison"><div><strong>Before review</strong><p>{c.original.text}</p></div><div><strong>After review</strong><p>{c.edit.operation.action} · {c.edit.reverification}</p><p>{c.edit.reason}</p></div></div>}<Fields data={c}/><h4>Evidence references</h4>{refs([...new Set([...(c.original.evidence_ids??[]),...(c.finding?.supporting_evidence_ids??[]),...(c.finding?.contradictory_evidence_ids??[])])],'Evidence')}</details>)}
    </>}
    {tab==='Diagnostics'&&<Card title="Research diagnostics">{localStages&&<section>
        <h4>Local stage outcomes</h4>
        {Object.entries(localStages).map(([stage,record])=><div key={stage}>
          <strong>{stage.replaceAll('_',' ')}</strong>
          <Fields data={{status:record.status,reason:record.reason,differential:record.differential_status,
            dispatches:record.attempts.some(attempt=>attempt.dispatched==null)?'Unavailable':record.attempts.filter(attempt=>attempt.dispatched).length,
            responses:record.attempts.filter(attempt=>attempt.response_returned).length,
            validated:record.attempts.filter(attempt=>attempt.output_validated).length}}/>
        </div>)}
        <Fields data={{structural_checks:r.critic.structural_status,semantic_claims_checked:coverage.checked,
          verified_claim_verdicts:coverage.verdict_counts,refinement:r.critic.refinement_validation}}/>
      </section>}<button onClick={()=>void navigator.clipboard.writeText(JSON.stringify({run_id:run.run_id,configuration:run.configuration,report_id:r.report_id,content_sha256:r.content_sha256},null,2)).catch(()=>setError('Could not copy diagnostics.'))}>Copy reproducibility identifiers</button><Fields data={diagnostics}/></Card>}
  </div>
}
