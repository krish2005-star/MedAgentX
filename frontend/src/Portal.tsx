import {useEffect,useState,type FormEvent,type ReactNode} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity, ClipboardPlus, FileText, History, LogOut, UploadCloud, UserRound} from 'lucide-react'
import {PatientAssessment} from './Patient'
import type {Models} from './api'
import type {components} from './portal-contracts'
import './style.css'
import './portal.css'

type Types=components['schemas']
type Profile=Types['Profile']
type RecordEntry=Types['Record']
type DocumentEntry=Types['Document']
type Page='Home'|'Assessment'|'Upload'|'Reports'|'History'|'Profile'
const base='/api/v1/portal'
class Failure extends Error {
  constructor(public status:number,message:string){super(message)}
}
async function request(path:string,method='GET',data?:unknown) {
  const response=await fetch(base+path,{method,credentials:'same-origin',
    headers:method==='POST'?{'Content-Type':'application/json'}:undefined,
    body:method==='POST'?JSON.stringify(data??{}):undefined})
  if(!response.ok) {
    const error=await response.json().catch(()=>({}))
    throw new Failure(response.status,error.message??'Unable to complete the request.')
  }
  return response
}
async function json<T>(path:string,method='GET',data?:unknown):Promise<T>{
  return (await request(path,method,data)).json()
}
function save(blob:Blob,name:string){
  const url=URL.createObjectURL(blob)
  const link=document.createElement('a')
  link.href=url;link.download=name;link.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}

const fields=[
  ['Demographics',[['age','Age'],['gender','Gender']]],
  ['Symptoms',[['chief_complaint','Chief complaint'],['symptoms','Symptoms'],['duration','Duration'],['severity','Severity'],['progression','Progression']]],
  ['Medical history',[['conditions','Existing conditions and medical history'],['medications','Medications'],['allergies','Allergies']]],
  ['Measurements and concerns',[['vitals','Available vital signs'],['investigations','Investigation results'],['additional','Additional health concerns']]],
] as const

function Intake({submit,local,warning,setWarning,busy,transferred}:{
  submit:(intake:Models['PatientIntake'],local:boolean)=>Promise<void>;local:boolean;warning:string;setWarning:(value:string)=>void;busy:boolean;transferred?:string
}){
  const [confirmed,setConfirmed]=useState(false)
  function send(event:FormEvent<HTMLFormElement>){
    event.preventDefault()
    const form=new FormData(event.currentTarget)
    const warningSign=form.get('warning_signs')
    const intake:Models['PatientIntake']={synthetic:confirmed,age:form.get('age')?Number(form.get('age')):null,
      warning_signs:warningSign==='yes'?true:warningSign==='no'?false:null}
    for(const [,group] of fields)for(const [key] of group) {
      if(key!=='age')intake[key]=String(form.get(key)??'').trim()||null
    }
    if(intake.warning_signs)setWarning('If these symptoms are happening now, seek emergency medical help. Do not wait for this assessment.')
    void submit(intake,(event.nativeEvent as SubmitEvent).submitter?.getAttribute('value')==='local')
  }
  return <form className="card form patient-intake" onSubmit={send}>
    <p className="danger">For possible emergency symptoms, seek emergency help immediately. Do not wait for this assessment.</p>
    {fields.map(([title,group])=><section className="intake-section" key={title}><h2>{title}</h2><div className="intake-grid">
      {group.map(([key,label])=><label key={key}>{label}{key==='age'?<input name={key} type="number" min={0} max={125}/>:
        <textarea name={key} maxLength={1024} rows={2} defaultValue={key==='additional'?transferred??'':undefined}/>}</label>)}</div></section>)}
    <section className="intake-section"><h2>Safety screening</h2>
      <label>Are emergency warning signs present?
        <small>Examples include chest pain with trouble breathing, severe difficulty breathing, or sudden face drooping or trouble speaking.</small>
        <select name="warning_signs" onChange={e=>setWarning(e.target.value==='yes'?'If these symptoms are happening now, seek emergency medical help. Do not wait for this assessment.':'')}>
          <option value="">Unknown</option><option value="yes">Yes</option><option value="no">No</option>
        </select>
      </label>
      {warning&&<p className="danger" role="alert">{warning}</p>}
    </section>
    <label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> I confirm all details are synthetic.</label>
    <div className="toolbar">
      <button className="primary" disabled={!confirmed||busy} value="offline">Run offline assessment</button>
      {local&&<button disabled={!confirmed||busy} value="local">Run approved local assessment</button>}
    </div>
  </form>
}

function Upload({uploaded,error}:{uploaded:(doc:DocumentEntry)=>void;error:(e:Error)=>void}){
  const [file,setFile]=useState<File>()
  const [confirmed,setConfirmed]=useState(false)
  const [progress,setProgress]=useState<number>()
  const [drop,setDrop]=useState(false)
  function send(event:FormEvent){
    event.preventDefault()
    if(!file||!confirmed||progress!==undefined)return
    if(file.size>5*1024**2){error(new Error('Choose a document up to 5 MiB.'));return}
    const media=file.type||(/\.pdf$/i.test(file.name)?'application/pdf':/\.png$/i.test(file.name)?'image/png':'image/jpeg')
    const xhr=new XMLHttpRequest()
    xhr.open('POST',base+'/documents?synthetic=true&filename='+encodeURIComponent(file.name))
    xhr.timeout=50000
    xhr.setRequestHeader('Content-Type',media)
    setProgress(0)
    xhr.upload.onprogress=e=>{if(e.lengthComputable)setProgress(Math.round(e.loaded*100/e.total))}
    xhr.onload=()=>{
      setProgress(undefined)
      try{
        const body=JSON.parse(xhr.responseText)
        if(xhr.status!==201)throw new Failure(xhr.status,body.message??'Upload failed.')
        uploaded(body)
      }catch(e){error(e as Error)}
    }
    const failed=()=>{setProgress(undefined);error(new Error('Upload did not complete. Check My Medical Reports before trying again.'))}
    xhr.onerror=failed
    xhr.ontimeout=failed
    xhr.send(file)
  }
  return <form className="card form" onSubmit={send}>
    <div className={'portal-drop'+(drop?' active':'')} onDragOver={e=>{e.preventDefault();setDrop(true)}}
      onDragLeave={()=>setDrop(false)} onDrop={e=>{e.preventDefault();setDrop(false);setFile(e.dataTransfer.files[0])}}>
      <UploadCloud size={32}/><label>Select a hospital report<input type="file" accept=".pdf,.png,.jpg,.jpeg" onChange={e=>setFile(e.target.files?.[0])}/></label>
      <p>Drop a PDF, PNG or JPEG here. Maximum 5 MiB.</p>{file&&<strong>{file.name}</strong>}
    </div>
    <label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> This document contains synthetic data only.</label>
    {progress!==undefined&&<div role="status"><progress value={progress} max={100}/> {progress===100?'Extracting document text…':`Uploading ${progress}%`}</div>}
    <button disabled={!file||!confirmed||progress!==undefined} className="primary">Upload report</button>
  </form>
}

function DocumentView({doc,manage,onTransfer}:{doc:DocumentEntry;manage:(path:string,method:string,value?:unknown)=>Promise<boolean>;onTransfer:(text:string)=>void}){
  const [text,setText]=useState(doc.corrected??doc.extracted)
  const [saved,setSaved]=useState(doc.corrected??'')
  const [image,setImage]=useState('')
  useEffect(()=>{
    if(doc.media!=='image/png'&&doc.media!=='image/jpeg')return
    const controller=new AbortController()
    let url=''
    void fetch(base+`/records/${doc.id}/download`,{signal:controller.signal}).then(async response=>{
      if(response.ok&&!controller.signal.aborted){
        const blob=await response.blob()
        if(!controller.signal.aborted){url=URL.createObjectURL(blob);setImage(url)}
      }
    }).catch(()=>{})
    return ()=>{controller.abort();if(url)URL.revokeObjectURL(url)}
  },[doc.id,doc.media])
  const messages:Record<string,string>={
    text_review_required:'Text extracted from up to five PDF pages. Verify all values against the original.',
    ocr_review_required:'OCR text is unverified and may contain errors. Compare it with the original before saving corrections.',
    failed:'Extraction failed or the local extraction tools were unavailable.',
    unreadable:'No readable text was found.',
  }
  return <section className="card">
    <h2>{doc.title}</h2><p className="notice">{messages[doc.state]??'Extraction status unavailable.'}</p>
    <a href={base+`/records/${doc.id}/download`}>Download original document</a>
    {image&&<img className="portal-document-image" src={image} alt="Uploaded document preview"/>}
    <details open><summary>Extracted text preview</summary><pre className="portal-pre">{doc.extracted||'No text available.'}</pre></details>
    <form className="form" onSubmit={e=>{e.preventDefault();void manage(`/records/${doc.id}/correction`,'POST',{text}).then(ok=>{if(ok)setSaved(text)})}}>
      <label>Corrected text<textarea rows={7} value={text} maxLength={24000} onChange={e=>setText(e.target.value)}/></label>
      <button>Save corrections</button>
    </form>
    {saved&&saved===text&&saved.length<=1024&&<button type="button" onClick={()=>onTransfer(saved)}>Use reviewed text in assessment intake</button>}
    <p className="muted">Only text you save and explicitly transfer is added to the intake. Review it in the assessment form before submitting.</p>
  </section>
}

function App(){
  const [user,setUser]=useState<Profile>()
  const [loading,setLoading]=useState(true)
  const [token,setToken]=useState(()=>new URLSearchParams(location.hash.slice(1)).get('reset')??'')
  const [auth,setAuth]=useState<'login'|'register'|'forgot'|'reset'>(()=>token?'reset':'login')
  const [page,setPage]=useState<Page>('Home')
  const [records,setRecords]=useState<RecordEntry[]>([])
  const [opened,setOpened]=useState('')
  const [document,setDocument]=useState<DocumentEntry>()
  const [patient,setPatient]=useState<Models['PatientReport']>()
  const [error,setError]=useState('')
  const [notice,setNotice]=useState('')
  const [warning,setWarning]=useState('')
  const [search,setSearch]=useState('')
  const [busy,setBusy]=useState(false)
  const [local,setLocal]=useState(false)
  const [transferred,setTransferred]=useState('')
  function clear(){
    setUser(undefined);setRecords([]);setOpened('');setDocument(undefined);setPatient(undefined)
    setPage('Home');setWarning('');setSearch('');setNotice('');setLocal(false);setTransferred('')
  }
  function fail(e:unknown){
    if(e instanceof Failure&&e.status===401&&user){clear();setAuth('login');setError('Your session expired. Sign in again.')}
    else setError(e instanceof Error?e.message:'Unable to complete the request.')
  }
  useEffect(()=>{
    if(location.hash.startsWith('#reset=')){history.replaceState(null,'',location.pathname);setLoading(false);return}
    void json<Profile>('/profile').then(setUser).catch(e=>{if(e.status!==401)setError(e.message)}).finally(()=>setLoading(false))
  },[])
  useEffect(()=>{
    if(!user)return
    let active=true
    async function refresh(){
      try{
        const items=await json<RecordEntry[]>('/records')
        if(active)setRecords(items)
      }catch(e){if(active)fail(e)}
    }
    void refresh()
    const timer=setInterval(()=>void refresh(),2500)
    void json<{local_available:boolean}>('/assessment-options').then(r=>{if(active)setLocal(r.local_available)}).catch(()=>{})
    return ()=>{active=false;clearInterval(timer)}
  },[user])
  const pageRecords=records.filter(record=>page==='History'?record.kind==='assessment':
    page==='Reports'?record.kind==='document':false)
  const selected=pageRecords.find(record=>record.id===opened)
  useEffect(()=>{
    if(!selected||selected.kind!=='assessment'||['pending','failed','interrupted'].includes(selected.state))return
    let active=true
    void json<Models['PatientReport']>(`/records/${selected.id}/report`).then(r=>{if(active)setPatient(r)}).catch(e=>{if(active)fail(e)})
    return ()=>{active=false}
  },[selected?.id,selected?.state])
  async function action(operation:()=>Promise<void>){
    setBusy(true);setError('');setNotice('')
    try{await operation()}catch(e){fail(e)}finally{setBusy(false)}
  }
  function open(item:RecordEntry){
    setPage(item.kind==='assessment'?'History':'Reports');setOpened(item.id);setDocument(undefined);setPatient(undefined)
    if(item.kind==='document')void json<DocumentEntry>(`/records/${item.id}/document`)
      .then(setDocument).catch(fail)
  }
  function navigate(next:Page){setOpened('');setDocument(undefined);setPatient(undefined);setPage(next);setError('');setNotice('');setSearch('')}
  function authSubmit(event:FormEvent<HTMLFormElement>){
    event.preventDefault()
    const values=Object.fromEntries(new FormData(event.currentTarget))
    void action(async()=>{
      if(auth==='forgot'){await request('/forgot-password','POST',values);setNotice('If the account exists and delivery is configured, a reset link will be sent.');return}
      if(auth==='reset'){await request('/reset-password','POST',{...values,token});setToken('');setAuth('login');setNotice('Password updated. Sign in with your new password.');return}
      setUser(await json<Profile>('/'+auth,'POST',values))
    })
  }
  const banners=<>{error&&<p className="danger" role="alert">{error}</p>}{notice&&<p className="notice" role="status">{notice}</p>}</>
  if(loading)return <main className="portal-auth"><p role="status">Loading patient portal…</p></main>
  if(!user)return <main className="portal-auth"><div className="portal-auth-info"><Activity size={40}/><h1>MedAgentX</h1>
    <p>Review synthetic assessments and organize medical reports in your private workspace.</p></div>
    <section className="card"><h2>{{login:'Sign in',register:'Create an account',forgot:'Forgot password',reset:'Reset password'}[auth]}</h2>
      {banners}<form className="form" key={auth} onSubmit={authSubmit}>
        {auth==='register'&&<label>Name<input name="name" autoComplete="name" required maxLength={80}/></label>}
        {auth!=='reset'&&<label>Email<input name="email" type="email" autoComplete="email" required maxLength={254}/></label>}
        {auth!=='forgot'&&<label>{auth==='reset'?'New password':'Password'}<input name="password" type="password"
          autoComplete={auth==='login'?'current-password':'new-password'} required minLength={auth==='login'?1:12} maxLength={128}/></label>}
        <button className="primary" disabled={busy}>{{login:'Sign in',register:'Register',forgot:'Send reset link',reset:'Set password'}[auth]}</button>
      </form>
      <div className="toolbar">
        {auth!=='login'&&<button onClick={()=>{setAuth('login');setError('');setNotice('')}}>Back to sign in</button>}
        {auth==='login'&&<><button onClick={()=>{setAuth('register');setError('');setNotice('')}}>Create account</button>
          <button onClick={()=>{setAuth('forgot');setError('');setNotice('')}}>Forgot password</button></>}
      </div>
    </section>
  </main>
  const links:[Page,string,ReactNode][]=[
    ['Home','Overview',<Activity key="icon" size={19}/>],['Assessment','Start Health Assessment',<ClipboardPlus key="icon" size={19}/>],
    ['Upload','Upload Hospital Report',<UploadCloud key="icon" size={19}/>],['Reports','My Medical Reports',<FileText key="icon" size={19}/>],
    ['History','Assessment History',<History key="icon" size={19}/>],['Profile','Profile',<UserRound key="icon" size={19}/>],
  ]
  async function download(path:string,name:string){await action(async()=>save(await (await request(path)).blob(),name))}
  const filtered=pageRecords.filter(record=>{
    const complaint=record.kind==='assessment'&&opened===record.id?patient?.facts['Chief complaint']:undefined
    return (complaint??record.title).toLowerCase().includes(search.toLowerCase())
  })
  const rows=(items:RecordEntry[])=><ul className="portal-records">{items.map(record=>{
    const complaint=record.kind==='assessment'&&opened===record.id?patient?.facts['Chief complaint']:undefined
    return <li key={record.id} data-record-kind={record.kind} data-record-id={record.id}><button onClick={()=>open(record)}><FileText size={19}/><span>{complaint??record.title}
      <small>{new Date(record.created).toLocaleDateString()} · {record.state.replaceAll('_',' ')}</small></span></button></li>
  })}</ul>
  return <div className="shell"><aside className="sidebar"><div className="identity"><span className="mark"><Activity size={23}/></span>
    <div><strong>MedAgentX</strong><small>Patient portal</small></div></div>
    <nav aria-label="Patient navigation">{links.map(([id,label,icon])=><button key={id} aria-current={page===id?'page':undefined}
      onClick={()=>navigate(id)}>{icon}{label}</button>)}</nav></aside>
    <main><header className="top"><span>{user.name}</span><button onClick={()=>void action(async()=>{await request('/logout','POST');clear();setAuth('login')})}><LogOut size={17}/> Sign out</button></header>
      <div className="content portal-content">{banners}
      <p className="muted">Use synthetic information only. Assessments require qualified clinical review.</p>
      <h1>{page==='Home'?'Your health workspace':links.find(x=>x[0]===page)?.[1]}</h1>
      {page==='Home'&&<><div className="portal-welcome"><h2>Welcome, {user.name}</h2><div className="toolbar">
        <button className="primary" onClick={()=>navigate('Assessment')}>Start Health Assessment</button>
        <button onClick={()=>navigate('Upload')}>Upload Hospital Report</button></div></div>
        <section className="card"><h2>Recent reports</h2>{records.length?rows(records.slice(0,5)):<p>No reports yet.</p>}</section></>}
      {page==='Assessment'&&<Intake key={transferred} transferred={transferred} busy={busy} local={local} warning={warning} setWarning={setWarning} submit={(intake,isLocal)=>action(async()=>{
        const result=await json<{urgent_warning:string|null}>('/safety','POST',intake)
        setWarning(result.urgent_warning??'')
        const receipt=await json<Types['Receipt']>('/assessments','POST',{intake,mode:isLocal?'local':'offline'})
        setTransferred('');setPage('History');setOpened(receipt.id);setDocument(undefined);setPatient(undefined)
      })}/>}
      {page==='Upload'&&<Upload error={fail} uploaded={doc=>{setPage('Reports');setDocument(doc);setOpened(doc.id)}}/>}
      {(page==='Reports'||page==='History')&&<>
        {warning&&page==='History'&&opened&&!patient&&<p className="danger" role="alert">{warning}</p>}
        <section className="card"><label>Search {page==='History'?'assessments':'medical reports'}<input type="search" value={search} onChange={e=>setSearch(e.target.value)}/></label>
          {filtered.length?rows(filtered):<p>{search?'No matching '+(page==='History'?'assessments.':'medical reports.'):
            page==='History'?'No assessments yet.':'No uploaded medical reports yet.'}</p>}</section>
        {selected?.kind==='assessment'&&['pending','failed','interrupted'].includes(selected.state)&&
          <p role="status">{selected.state==='pending'?'Assessment in progress…':'This assessment ended without a report.'}</p>}
        {document?.id===opened&&<DocumentView key={opened} doc={document} onTransfer={text=>{setTransferred(text);navigate('Assessment');setNotice('Reviewed document text copied to Additional health concerns. Review all intake fields before submitting.')}} manage={async(path,method,value)=>{
          let succeeded=false
          await action(async()=>{await request(path,method,value);setNotice('Corrections saved.');succeeded=true})
          return succeeded
        }}/>}
        {patient&&<><PatientAssessment report={patient} onPDF={()=>void download(`/records/${opened}/pdf`,'medagentx-medical-assessment.pdf')}/>
          <button onClick={()=>void download(`/records/${opened}/report`,'medagentx-patient-report.json')}>Download report JSON</button></>}
        {opened&&<button onClick={()=>{if(window.confirm('Delete this report?'))void action(async()=>{
          await request(`/records/${opened}`,'DELETE');setRecords(records.filter(r=>r.id!==opened));setOpened('');setDocument(undefined);setPatient(undefined)
        })}}>Delete report</button>}
      </>}
      {page==='Profile'&&<div className="cards"><form className="card form" onSubmit={e=>{
        e.preventDefault();const values=Object.fromEntries(new FormData(e.currentTarget))
        void action(async()=>{setUser(await json<Profile>('/profile','POST',values));setNotice('Profile saved.')})
      }}><h2>Account details</h2><p>{user.email}</p><label>Name<input name="name" defaultValue={user.name} required maxLength={80}/></label>
        <button disabled={busy}>Save profile</button></form><form className="card form" onSubmit={e=>{
          e.preventDefault();const values=Object.fromEntries(new FormData(e.currentTarget))
          void action(async()=>{await request('/password','POST',values);clear();setAuth('login');setNotice('Password updated. Sign in again.')})
        }}><h2>Change password</h2><label>Current password<input name="current_password" type="password" autoComplete="current-password" required maxLength={128}/></label>
        <label>New password<input name="password" type="password" autoComplete="new-password" required minLength={12} maxLength={128}/></label>
        <button disabled={busy}>Update password</button></form></div>}
      </div>
    </main></div>
}

createRoot(document.getElementById('root')!).render(<App/>)
