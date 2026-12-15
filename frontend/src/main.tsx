import {useEffect,useRef,useState} from 'react'
import type {FormEvent} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity, ArrowRight, Database, FlaskConical, LayoutDashboard, ListChecks, Plus, Server, Archive, CircleHelp} from 'lucide-react'
import {api, HttpError, terminal, type Models} from './api'
import {Report} from './Report'
import {History,type Saved} from './History'
import {caseText,intakeFields,WorkflowTrace} from './Workspaces'
import {PatientAssessment,PatientIntake} from './Patient'
import './style.css'

type Page='Patient'|'Dashboard'|'New Case'|'Analysis'|'System'|'History'|'Laboratory'|'Help'
type Context={ready:Models['Readiness'];caps:Models['Capabilities'];samples:Models['SampleCase'][]}
function App() {
  const [page,setPage]=useState<Page>('Dashboard')
  const [workspace,setWorkspace]=useState<'clinical'|'research'>('clinical')
  const [context,setContext]=useState<Context>()
  const [run,setRun]=useState<Models['RunStatus']>()
  const [report,setReport]=useState<Models['ClinicalReport']>()
  const [patientRunId,setPatientRunId]=useState<string>()
  const [patientReport,setPatientReport]=useState<Models['PatientReport']>()
  const [patientWarning,setPatientWarning]=useState<string|null>(null)
  const [error,setError]=useState('')
  const [sample,setSample]=useState('')
  const [fields,setFields]=useState<Record<string,string>>({})
  const [unknown,setUnknown]=useState<string[]>([])
  const [step,setStep]=useState(0)
  const [records,setRecords]=useState<Saved[]>([])
  const [savedView,setSavedView]=useState<Saved>()
  const [success,setSuccess]=useState('')
  const [analysisView,setAnalysisView]=useState<'report'|'workflow'|'evidence'>('report')
  const text=caseText(fields,unknown)
  async function loadHistory(){
    try{setRecords(await api.history())}catch(e){setError((e as Error).message)}
  }
  function navigate(next:Page){
    setPage(next);setSuccess('')
    if(next==='New Case')setStep(0)
    if(next==='Analysis')setSavedView(undefined)
    if(next==='Dashboard'||next==='History'||next==='Laboratory')void loadHistory()
  }
  const [mode,setMode]=useState<Models['RunRequest']['execution_mode']>('mock')
  const [profile,setProfile]=useState('basic')
  const [retrieval,setRetrieval]=useState<NonNullable<Models['RunRequest']['retrieval']>>('none')
  const [consensus,setConsensus]=useState<NonNullable<Models['RunRequest']['consensus']>>('disabled')
  const [critic,setCritic]=useState<NonNullable<Models['RunRequest']['critic']>>('disabled')
  const [busy,setBusy]=useState(false)
  const [connecting,setConnecting]=useState(false)
  const [pollVersion,refresh]=useState(0)
  const [expiredRunId,setExpiredRunId]=useState<string>()
  const [elapsed,setElapsed]=useState(0)
  const lock=useRef(false)
  const id=run?.run_id
  const expired=!!id&&id===expiredRunId
  const activeRun=!!run&&!expired&&!terminal(run.state)
  const reportReady=!expired&&run?.report_available===true
  async function connect(){
    setConnecting(true);setError('')
    try {const [ready,caps,samples]=await Promise.all([api.ready(),api.capabilities(),api.samples()]);setContext({ready,caps,samples});setSample(previous=>previous||samples[0]?.id||'')}
    catch(e){setContext(undefined);setError((e as Error).message)}finally{setConnecting(false)}
  }
  useEffect(()=>{void connect();void loadHistory()},[])
  useEffect(()=>{
    if(!id) return
    const controller=new AbortController()
    let timer:number|undefined
    let failures=0
    async function poll(){
      try{
        const status=await api.status(id!,controller.signal)
        if(controller.signal.aborted)return
        setRun(status);setExpiredRunId(undefined);setError('');failures=0
        if(!terminal(status.state)) timer=window.setTimeout(poll,1000)
      }catch(e){
        if(controller.signal.aborted)return
        setError((e as Error).message)
        if(e instanceof HttpError&&e.status===404){setExpiredRunId(id);setReport(undefined)}
        else if(++failures<4) timer=window.setTimeout(poll,1000*2**failures)
      }
    }
    void poll()
    return ()=>{controller.abort();clearTimeout(timer)}
  },[id,pollVersion])
  useEffect(()=>{
    if(!id||!reportReady)return
    const controller=new AbortController()
    void api.report(id,controller.signal).then(data=>{if(!controller.signal.aborted)setReport(data)}).catch(e=>{if(!controller.signal.aborted)setError((e as Error).message)})
    if(id===patientRunId)void api.patientReport(id,controller.signal).then(data=>{
      if(!controller.signal.aborted)setPatientReport(data)
    }).catch(e=>{if(!controller.signal.aborted)setError((e as Error).message)})
    return ()=>controller.abort()
  },[id,reportReady,pollVersion,patientRunId])
  useEffect(()=>{
    const submitted=run?.submitted_at
    if(!submitted||!activeRun){setElapsed(0);return}
    const tick=()=>setElapsed(Math.max(0,Math.floor((Date.now()-Date.parse(submitted))/1000)))
    tick();const interval=setInterval(tick,1000)
    return ()=>clearInterval(interval)
  },[activeRun,run?.submitted_at])
  function clear(){setPatientRunId(undefined);setPatientReport(undefined);setPatientWarning(null);setRun(undefined);setExpiredRunId(undefined);setReport(undefined);setFields({});setUnknown([]);setStep(0);setSavedView(undefined);setError('');setPage('Dashboard')}
  const caps=context?.caps
  const selected=context?.samples.find(item=>item.id===sample)
  const profiles=caps?.profiles.filter(item=>item.execution_modes.includes(mode??'mock'))??[]
  const picked=profiles.find(item=>item.profile===profile)
  const valid=!!(caps?.execution_modes.includes(mode??'mock')&&(mode==='mock'?selected:text.trim()&&text.length<=caps.limits.max_case_chars)
      &&(profile==='custom'?caps.retrieval_modes.includes(retrieval)&&caps.consensus_modes.includes(consensus)&&caps.critic_modes.includes(critic)&&(critic==='disabled'||consensus!=='disabled'):picked))
  async function submit(event:FormEvent){
    event.preventDefault()
    if(step!==2||lock.current||!valid||activeRun)return
    lock.current=true;setBusy(true);setError('')
    try{
      const configuration=profile==='custom'?{retrieval,consensus,critic}:{profile:picked!.profile}
      const receipt=await api.submit({execution_mode:mode,...configuration,...(mode==='mock'?{sample_case_id:sample}:{patient_case:text})})
      setReport(undefined);setExpiredRunId(undefined);setSavedView(undefined);setAnalysisView('report');setRun(receipt);setPage('Analysis')
    }catch(e){setError((e as Error).message)}finally{lock.current=false;setBusy(false)}
  }
  function startPatient(receipt:Models['RunStatus'], warning:string|null){
    setPatientWarning(warning);setPatientReport(undefined);setPatientRunId(receipt.run_id)
    setReport(undefined);setExpiredRunId(undefined);setSavedView(undefined);setAnalysisView('report')
    setRun(receipt);setPage('Analysis')
  }
  async function downloadPatientPDF(){
    if(!id)return
    try {
      const url=URL.createObjectURL(await api.patientPDF(id))
      const anchor=document.createElement('a')
      anchor.href=url;anchor.download='medagentx-medical-assessment.pdf';anchor.click()
      window.setTimeout(()=>URL.revokeObjectURL(url),1000)
    }catch(e){setError((e as Error).message)}
  }
  async function remove(){
    if(!id||lock.current)return
    lock.current=true;setBusy(true)
    try{await api.remove(id);clear()}catch(e){setError((e as Error).message)}finally{lock.current=false;setBusy(false)}
  }
  async function save(){
    if(!id||lock.current)return
    lock.current=true;setBusy(true);setError('')
    try{await api.save(id);await loadHistory();setSuccess('Synthetic assessment saved locally.')}
    catch(e){setError((e as Error).message)}finally{lock.current=false;setBusy(false)}
  }
  async function deleteSaved(id:string){
    try{await api.deleteSaved(id);await loadHistory();setSuccess('Saved assessment deleted.')}
    catch(e){setError((e as Error).message)}
  }
  function openSaved(item:Saved){setSavedView(item);setAnalysisView('report');setPage('Analysis')}
  function clone(item:Saved){
    const options=item.run.configuration
    setMode('mock');setSample(item.sample_case_id);setProfile(options.profile??'custom')
    setRetrieval(options.retrieval);setConsensus(options.consensus);setCritic(options.critic)
    navigate('New Case')
  }
  const pages=[['Dashboard',LayoutDashboard],['New Case',Plus],['Analysis',Activity],['History',Archive],['Laboratory',FlaskConical],['System',Server],['Help',CircleHelp]] as const
  return <div className="shell"><aside className="sidebar"><div className="identity"><span className="mark"><Activity size={24}/></span><div><strong>MedAgentX</strong><small>Research workspace</small></div></div>
    <nav aria-label="Workspace">{pages.map(([label,Icon])=><button key={label} aria-current={page===label?'page':undefined} onClick={()=>navigate(label)}><Icon size={18}/>{label}</button>)}</nav>
    <div className="side-bottom"><FlaskConical size={18}/> Research prototype</div>
  </aside><main><header className="top"><span>Clinical decision support</span><button className="status" disabled={connecting} onClick={()=>void connect()}><span className={context?.ready.ready?'online':'offline'}/>{connecting?'Connecting':context?.ready.ready?'Backend ready':'Check backend'}</button></header>
  <div className="content"><div className="workspace-switch" role="group" aria-label="Workspace context">
    <button aria-pressed={workspace==='clinical'} onClick={()=>setWorkspace('clinical')}>Clinical Case Workspace</button>
    <button aria-pressed={workspace==='research'} onClick={()=>setWorkspace('research')}>Research Workspace</button>
  </div><p className="research-notice">Research decision support. Qualified clinical review is required before any clinical use.</p>{success&&<p role="status" className="notice">{success}</p>}{error&&<div className="danger" role="alert">{error}</div>}
    {page==='Dashboard'&&<>
      <section className="hero"><div className="hero-icon"><Activity size={32}/></div><h1>{workspace==='clinical'?'Clinical overview':'Research dashboard'}</h1><p>{workspace==='clinical'?'Review a synthetic case, inspect reported concerns and open the evidence behind each assessment.':'Compare configurations, review agent decisions and trace evidence and verification.'}</p><div className="toolbar">{workspace==='clinical'&&<button className="primary" onClick={()=>navigate('Patient')}><Plus size={17}/> Enter a new patient case</button>}<button className={workspace==='research'?'primary':undefined} onClick={()=>navigate('New Case')}>New case</button><button onClick={()=>{setMode('mock');navigate('New Case')}}>Select a demonstration case <ArrowRight size={16}/></button></div></section>
      <div className="cards metrics">{[['Mock execution',context?.ready.mock],['Live configuration',context?.ready.live],['Text corpus',context?.ready.artifacts.text],['PrimeKG excerpt',context?.ready.artifacts.graph]].map(([name,value])=><section className="card" key={name}><Database size={19}/><h3>{name}</h3><strong>{value??'Unavailable'}</strong></section>)}</div>
      <div className="dashboard-grid"><section className="card"><h2>Recent saved assessments</h2>{records.length?records.slice(0,3).map(item=><p key={item.run.run_id}><button className="link" onClick={()=>openSaved(item)}>{item.sample_case_id} · {item.run.configuration.profile??'custom'}</button></p>):<p>No saved assessments.</p>}<button onClick={()=>navigate('History')}>Open history</button></section><section className="card"><h2>Available workflow profiles</h2>{caps?.profiles.map(item=><p key={item.profile}><strong>{item.profile}</strong> · {item.retrieval} · {item.consensus} · {item.critic}</p>)}</section></div>
      <section className="card"><h2>Workflow</h2><ol className="pipeline">{['Plan','Retrieve','Assess','Synthesize','Verify','Report'].map(stage=><li key={stage}>{stage}</li>)}</ol></section>
      <section className="card"><h2>Specialist panel</h2><div className="cards">{caps?.specialists.map(role=><div key={role.id}><strong>{role.display_name}</strong><p className="muted">{role.description}</p></div>)??'Connect to discover specialists.'}</div></section>
    </>}
    {page==='Patient'&&<PatientIntake available={caps?.patient_demo_available===true} active={activeRun} onSubmit={startPatient}/>}
    {page==='New Case'&&<><h1>New case</h1><p className="muted">Use synthetic or appropriately de-identified data. Keep identifiable patient information out of submissions.</p>
      <form className="card form" onSubmit={submit}>
        <ol className="assessment-steps">{['Case details','Workflow configuration','Review and submit'].map((label,index)=><li key={label} aria-current={step===index?'step':undefined}>{label}</li>)}</ol>
        {step===0&&<>
        <label>Execution mode<select value={mode} onChange={e=>{setMode(e.target.value as typeof mode);setProfile('basic')}}>{(caps?.execution_modes??['mock']).map(value=><option key={value}>{value}</option>)}</select></label>
        {mode==='mock'?<><label>Synthetic case<select value={sample} onChange={e=>setSample(e.target.value)}>{context?.samples.map(s=><option value={s.id} key={s.id}>{s.id} · {s.type}</option>)}</select></label><p className="preview">{selected?.patient_case??'No bundled case available.'}</p></>:<><p className="notice">Live submissions are processed by the external provider and may consume quota.</p><div className="intake-grid">{intakeFields.map(label=><fieldset key={label}><legend>{label}</legend><textarea aria-label={label} disabled={unknown.includes(label)} value={fields[label]??''} onChange={e=>setFields({...fields,[label]:e.target.value})}/><label className="check"><input type="checkbox" checked={unknown.includes(label)} onChange={e=>setUnknown(e.target.checked?[...unknown,label]:unknown.filter(item=>item!==label))}/> Unknown</label></fieldset>)}</div></>}
        </>}{step===1&&<>
        <label>Workflow profile<select value={profile} onChange={e=>setProfile(e.target.value)}>{profiles.map(p=><option value={p.profile??''} key={p.profile}>{p.profile}</option>)}<option value="custom">Independent configuration</option></select></label>
        {profile==='custom'?<div className="cards">
          <label>Retrieval<select value={retrieval} onChange={e=>setRetrieval(e.target.value as typeof retrieval)}>{caps?.retrieval_modes.map(v=><option key={v}>{v}</option>)}</select></label>
          <label>Consensus<select value={consensus} onChange={e=>{setConsensus(e.target.value as typeof consensus);if(e.target.value==='disabled')setCritic('disabled')}}>{caps?.consensus_modes.map(v=><option key={v}>{v}</option>)}</select></label>
          <label>Critic<select value={critic} onChange={e=>setCritic(e.target.value as typeof critic)}>{caps?.critic_modes.filter(v=>consensus!=='disabled'||v==='disabled').map(v=><option key={v}>{v}</option>)}</select></label>
        </div>:picked&&<p>Retrieval: {picked.retrieval} · Consensus: {picked.consensus} · Critic: {picked.critic}</p>}
        </>}{step===2&&<><h2>Review case</h2><p className="preview">{mode==='mock'?selected?.patient_case:text}</p><p>{mode} · {profile==='custom'?`${retrieval} · ${consensus} · ${critic}`:picked?.profile}</p>
        {activeRun&&<p>One run is already active in this workspace.</p>}
        {!valid&&<p className="muted">Select an available case, mode and configuration to submit.</p>}
        <button className="primary" disabled={busy||!valid||activeRun}><ListChecks size={16}/>{busy?'Submitting…':'Submit case'}</button>
        </>}
        <div className="toolbar">{step>0&&<button type="button" onClick={()=>setStep(step-1)}>Back</button>}{step<2&&<button type="button" className="primary" disabled={!caps||(step===0&&(mode==='mock'?!selected:!fields['Chief complaint']?.trim()&&!fields.Symptoms?.trim()||text.length>caps.limits.max_case_chars))||(step===1&&!valid)} onClick={()=>setStep(step+1)}>{step===0?'Configure workflow':'Review case'}</button>}</div>
      </form></>}
    {(page==='History'||page==='Laboratory')&&<><History records={records} research={page==='Laboratory'} onOpen={openSaved} onClone={clone} onDelete={id=>void deleteSaved(id)}/>{page==='Laboratory'&&<button className="primary" onClick={()=>{setMode('mock');navigate('New Case')}}>Configure a new experiment</button>}</>}
    {page==='Help'&&<><h1>Help, safety and limitations</h1><section className="card"><h2>Run a demonstration</h2><p>Choose a bundled case, select a workflow profile, review the submission and watch the backend job status.</p><h2>Interpret the report</h2><p>Reported concern, provisional hypotheses and verification artifacts require qualified review. Graph relationships are associations. Verification coverage measures processed claims.</p><h2>Privacy and retention</h2><p>Live execution requires server configuration. Save is restricted to bundled mock reports. Remove saved records separately from active run receipts. Downloaded files remain under your control.</p></section></>}
    {page==='Analysis'&&workspace==='clinical'&&!savedView&&run&&run.run_id===patientRunId&&<><h1>Patient assessment</h1>
      {!patientReport&&patientWarning&&<p className="danger" role="alert">{patientWarning}</p>}
      {expired?<p role="status">This assessment has expired.</p>:patientReport?<PatientAssessment report={patientReport} onPDF={()=>void downloadPatientPDF()}/>:
        <p role="status">{run.state==='failed'?'The assessment could not be completed.':'Preparing the medical assessment…'}</p>}
    </>}
    {page==='Analysis'&&(report??savedView?.report)?.case.case_id==='case_003'&&run?.execution_mode!=='live'&&
      <p className="notice" role="status">Case 003 contains chest and breathing symptoms. Its historical mock risk label and specialist selection are software fixtures. They cannot be used to assess urgency.</p>}
    {page==='Analysis'&&(workspace==='research'||savedView||!run||run.run_id!==patientRunId)&&<><h1>Analysis workspace</h1>{workspace==='research'&&run?.run_id===patientRunId&&patientReport?.notice&&<p className="notice">{patientReport.notice} Step counts for this offline run represent local responses.</p>}{savedView?<Report key={savedView.run.run_id+workspace} report={savedView.report} run={savedView.run} initialView={workspace} archived/>:run?<><section className="card run"><div role="status"><strong>{expired?'Expired':run.state}</strong>{!expired&&<p>{run.execution_mode} · Workflow {run.workflow?.status??'pending'} · Report {run.report_status??'pending'}{activeRun&&` · ${elapsed}s elapsed`}</p>}{!expired&&run.error_code&&<p>{run.error_code}</p>}</div><div className="toolbar"><button onClick={()=>refresh(v=>v+1)}>Refresh status</button>{expired?<button onClick={clear}>Dismiss expired run</button>:<button disabled={busy||run.state==='running'} onClick={()=>void remove()}>Delete run</button>}</div>{activeRun&&<small>The backend may continue processing if you leave this page.</small>}</section>{!expired&&<><nav className="tabs" aria-label="Analysis views">{(['workflow','report','evidence'] as const).map(view=><button key={view} aria-pressed={analysisView===view} onClick={()=>setAnalysisView(view)}>{view==='workflow'?'Workflow trace':view==='report'?'Clinical report':'Evidence explorer'}</button>)}</nav>
    {analysisView==='workflow'?<WorkflowTrace run={run} report={report}/>:report?<>{run.execution_mode==='mock'&&report.validation_status==='passed'&&<button className="no-print" disabled={busy} onClick={()=>void save()}>Save synthetic assessment</button>}<Report key={report.report_id+workspace+analysisView} report={report} run={run} initialView={analysisView==='evidence'?'evidence':workspace}/></>:reportReady&&!error&&<p role="status">Loading report…</p>}</>}</>:<p>Submit a case to view its analysis.</p>}</>}
    {page==='System'&&<><h1>System information</h1><section className="card"><h2>API readiness</h2><p>API {caps?.api_version??'unavailable'} · Report schema {caps?.report_schema_version??'unavailable'}</p><p>Mock: {context?.ready.mock??'unavailable'} · Live configuration: {context?.ready.live??'unavailable'}</p><p>Case and report data are held in this browser session. Report downloads create local files.</p><button disabled={busy} onClick={clear}>Clear browser session</button></section></>}
  </div></main></div>
}
createRoot(document.getElementById('root')!).render(<App/>)
