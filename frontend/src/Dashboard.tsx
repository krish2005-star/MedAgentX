import {Activity, ArrowRight, Brain, CheckCircle2, ClipboardList, Database, FileText, FlaskConical, GitBranch, HeartPulse, Layers3, Plus, ShieldCheck, Stethoscope} from 'lucide-react'
import type {Models} from './api'
import type {Saved} from './History'

type Context={ready:Models['Readiness'];caps:Models['Capabilities'];samples:Models['SampleCase'][]}
type Props={
  workspace:'clinical'|'research';context?:Context;records:Saved[];run?:Models['RunStatus'];
  onPatient:()=>void;onNew:()=>void;onDemo:()=>void;onHistory:()=>void;onOpen:(item:Saved)=>void;onAnalysis:()=>void
}

export function Dashboard({workspace,context,records,run,onPatient,onNew,onDemo,onHistory,onOpen,onAnalysis}:Props){
  const clinical=workspace==='clinical'
  const ready=context?.ready
  const caps=context?.caps
  const metrics=[
    {label:'Local case access',value:caps?caps.local_patient_available?'Available':'Gated / unavailable':'Unavailable',icon:ShieldCheck,note:'Server-controlled authorization'},
    {label:'Text corpus',value:ready?.artifacts.text??'Unavailable',icon:Database,note:'Retrieved document evidence'},
    {label:'Knowledge graph',value:ready?.artifacts.graph??'Unavailable',icon:GitBranch,note:'PrimeKG relationship evidence'},
    {label:'Gemini configuration',value:ready?.live??'Unavailable',icon:FlaskConical,note:'External access is separately gated'},
  ]
  const pipeline=[
    {label:'Plan',icon:ClipboardList,description:'Select relevant roles'},
    {label:'Retrieve',icon:Database,description:'Scope source evidence'},
    {label:'Assess',icon:Stethoscope,description:'Specialist responses'},
    {label:'Synthesize',icon:Layers3,description:'Consensus and dissent'},
    {label:'Verify',icon:ShieldCheck,description:'Critic and refinement'},
    {label:'Report',icon:FileText,description:'Validated output'},
  ]
  return <div className="dashboard">
    <section className="dashboard-welcome">
      <div className="welcome-copy">
        <div className="eyebrow"><Activity size={16}/> {clinical?'Clinical case workspace':'Research workspace'}</div>
        <h1>{clinical?'Clinical overview':'Research dashboard'}</h1>
        <p>{clinical?'Start a synthetic assessment, inspect the reported concerns, and review the evidence behind each result.':'Compare configurations and inspect model, retrieval, verification, and reproducibility evidence.'}</p>
        <div className="toolbar">
          {clinical&&<button className="primary" onClick={onPatient}><Plus size={18}/> Enter a new patient case</button>}
          <button className={clinical?'welcome-secondary':'primary'} onClick={onNew}>New case <ArrowRight size={16}/></button>
          <button className="welcome-secondary" onClick={onDemo}>Select a demonstration case <ArrowRight size={16}/></button>
        </div>
      </div>
      <div className="welcome-aside" aria-label="Current execution access">
        <div className="welcome-emblem"><HeartPulse size={42} strokeWidth={1.4}/></div>
        <div><span className="welcome-kicker">Execution access</span><strong>{ready?.mock==='ready'?'Offline workspace available':'Check backend connection'}</strong></div>
        <div className="welcome-access"><span>Local approved case</span><b>{caps?.local_patient_available?'Available':caps?'Gated':'Unknown'}</b></div>
        <div className="welcome-access"><span>Gemini approved case</span><b>{caps?.patient_demo_available?'Available':caps?'Gated':'Unknown'}</b></div>
      </div>
    </section>
    <div className="status-grid" aria-label="Backend capabilities">{metrics.map(({label,value,icon:Icon,note})=><section className="status-tile" key={label}>
      <div className="tile-icon"><Icon size={21} strokeWidth={1.7}/></div><div><p>{label}</p><strong>{value}</strong><small>{note}</small></div>
    </section>)}</div>
    <section className="card workflow-overview">
      <div className="section-heading"><div><h2>Assessment workflow</h2><p className="muted">Workflow architecture · actual execution outcomes appear in Analysis.</p></div>
      {run&&<button onClick={onAnalysis}>Open analysis <ArrowRight size={16}/></button>}</div>
      <ol className="workflow-steps">{pipeline.map(({label,icon:Icon,description})=><li key={label}><span className="workflow-icon"><Icon size={21} strokeWidth={1.7}/></span><strong>{label}</strong><small>{description}</small></li>)}</ol>
    </section>
    <div className="overview-columns">
      <section className="card recent-assessments"><div className="section-heading"><div><h2>Recent saved assessments</h2><p className="muted">Locally saved bundled mock reports</p></div><button onClick={onHistory}>Open history <ArrowRight size={15}/></button></div>
      {records.length?<div className="recent-list">{records.slice(0,4).map(item=><button className="recent-row" key={item.run.run_id} onClick={()=>onOpen(item)}><span className="list-icon"><FileText size={18}/></span><span><strong>{item.sample_case_id}</strong><small>{item.run.configuration.profile??'custom'}</small></span><span className="state-tag">{item.report.status}</span><ArrowRight size={16}/></button>)}</div>:<div className="empty-state"><FileText size={31} strokeWidth={1.4}/><strong>No saved assessments.</strong><p>Completed bundled demonstration reports can be saved from Analysis.</p><button onClick={onDemo}>Start a demo</button></div>}
      </section>
      <section className="card available-profiles"><h2>Available workflow profiles</h2><p className="muted">Configurations exposed by the server</p>
        {caps?.profiles.length?<ul className="profile-list">{caps.profiles.map(item=><li key={item.profile}><CheckCircle2 size={18}/><span><strong>{item.profile??'Custom'}</strong><small>{item.retrieval} · {item.consensus} · {item.critic}</small></span></li>)}</ul>:<p>Connect to discover profiles.</p>}
      </section>
    </div>
    <section className="card specialist-panel">
      <div className="section-heading"><div><h2>Specialist panel</h2><p className="muted">Available roles; the Planner selects relevant specialists for each case.</p></div></div>
      <div className="specialist-grid">{caps?.specialists.map(role=><article className="specialist-tile" key={role.id}><span className="tile-icon"><Brain size={20} strokeWidth={1.7}/></span><strong>{role.display_name}</strong><p>{role.description}</p></article>)??<p>Connect to discover specialists.</p>}</div>
    </section>
  </div>
}
