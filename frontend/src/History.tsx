import {useState} from 'react'
import {type Models} from './api'
import {ResearchResults} from './ResearchResults'

export type Saved = Models['ArchivedAssessment']
export function History({records,research,onOpen,onDelete,onClone}:{records:Saved[];research:boolean;onOpen:(item:Saved)=>void;onDelete:(id:string)=>void;onClone:(item:Saved)=>void}) {
  const [filter,setFilter]=useState('')
  const [left,setLeft]=useState('')
  const [right,setRight]=useState('')
  const matches=records.filter(item=>`${item.sample_case_id} ${item.run.configuration.profile??'custom'} ${item.report.status}`.toLowerCase().includes(filter.toLowerCase()))
  const selection=[left,right].map(id=>records.find(item=>item.run.run_id===id))
  function exportSnapshot() {
    const data=selection.filter(item=>item!==undefined).map(item=>({case_id:item.sample_case_id, report_id:item.report.report_id,configuration:item.run.configuration,workflow:item.run.workflow,reproducibility:item.report.reproducibility}))
    const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))
    const link=document.createElement('a');link.href=url;link.download='medagentx-comparison.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
  }
  return <><h1>{research?'Research laboratory':'Assessment history'}</h1>
    {research?<ResearchResults/>:<p>Saved bundled mock assessments. Local history retains up to 50 entries for seven days. Downloads are separate files.</p>}
    {research?<section className="card"><h2>Compare saved configurations</h2><div className="cards">{[left,right].map((id,index)=><label key={index}>{index?'Comparison run':'Reference run'}<select value={id} onChange={e=>(index?setRight:setLeft)(e.target.value)}><option value="">Choose a saved assessment</option>{records.map(item=><option key={item.run.run_id} value={item.run.run_id}>{item.sample_case_id} · {item.run.configuration.profile??'custom'} · {item.report.report_id}</option>)}</select></label>)}</div>
      <div className="cards">{selection.map((item,index)=>item&&<article className="card" key={index}><h3>{item.sample_case_id}</h3><dl>{Object.entries({...item.run.configuration,report:item.report.status,highest_reported_concern:item.report.safety.highest_reported_concern,evidence_records:Object.keys(item.report.evidence).length,checked_claims:item.report.critic.coverage?.checked,workflow_seconds:item.run.workflow?.latency_seconds,model_attempts:item.run.workflow?.model_attempt_count,tokens:item.run.workflow?.usage.total_tokens,content_hash:item.report.content_sha256}).map(([key,value])=><div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{value??'Unavailable'}</dd></div>)}</dl><button onClick={()=>onOpen(item)}>Open compared report</button></article>)}</div>
      <button disabled={!selection.some(Boolean)} onClick={exportSnapshot}>Export reproducibility snapshot</button></section>:null}
    <section className="card history-list"><h2>Saved assessments</h2><label>Filter by case, profile or status<input type="search" value={filter} onChange={e=>setFilter(e.target.value)}/></label>
    {matches.length?<div className="table-wrap"><table><thead><tr><th>Case</th><th>Profile and report status</th><th>Actions</th></tr></thead><tbody>{matches.map(item=><tr key={item.run.run_id}><th scope="row">{item.sample_case_id}</th><td>{item.run.configuration.profile??'custom'} · {item.report.status}</td><td><div className="toolbar"><button onClick={()=>onOpen(item)}>Open report</button><button onClick={()=>onClone(item)}>Clone configuration</button><button onClick={()=>onDelete(item.run.run_id)}>Delete saved assessment</button></div></td></tr>)}</tbody></table></div>:<p>No matching saved assessments. Save a mock report from the analysis workspace to get started.</p>}</section>
  </>
}
