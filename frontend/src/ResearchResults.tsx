import results from './fixtures/research-results-v1.json'

const documentRanking: Record<string, string> = {
  bm25: 'BM25',
  bm25_tfidf_lsa_rrf: 'BM25 + dense (RRF)',
}
const protocolLabel = (version: string) => version.replace(/^(.*)-draft$/, 'draft $1')

export function ResearchResults() {
  const {current, historical_offline: historical, historical_stage_a: stageA} = results
  const metrics = [
    ['Configurations', current.configurations],
    ['Bundled development cases', current.cases],
    ['Completed workflows', current.workflows_completed],
    ['Completed reports', current.reports_completed],
    ['Mocked model invocations', current.mocked_model_invocations],
    ['Gemini requests', current.provider_requests],
  ] as const

  return <>
    <section className="card" aria-labelledby="current-experiment">
      <h2 id="current-experiment">Current corrected offline experiment — {protocolLabel(current.protocol_version)}</h2>
      <p><strong>Execution mode:</strong> {current.execution_mode === 'mocked' ? 'Offline fixtures (mocked)' : current.execution_mode}</p>
      <p><strong>Experiment ID:</strong> <code>{current.experiment_id}</code></p>
      <dl className="dashboard-grid">
        {metrics.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl>
      <p className="muted">Latency measures offline software execution with deterministic model replies. Live model latency is unmeasured for this experiment.</p>
      <div className="table-wrap">
        <table className="matrix research-results-table">
          <caption>Corrected fixture results by configuration</caption>
          <thead><tr>
            <th scope="col">Configuration</th>
            <th scope="col">Document ranking</th>
            <th scope="col">Knowledge graph</th>
            <th scope="col">Complete workflows</th>
            <th scope="col">Complete reports</th>
            <th scope="col">Median offline workflow (ms)</th>
          </tr></thead>
          <tbody>{current.arms.map(arm => <tr key={arm.id}>
            <th scope="row">{arm.id}</th>
            <td>{arm.document_ranking === null ? 'None' : documentRanking[arm.document_ranking]}</td>
            <td>{arm.knowledge_graph ?? 'None'}</td>
            <td>{arm.workflows_completed}</td>
            <td>{arm.reports_completed}</td>
            <td>{(arm.median_workflow_seconds * 1000).toFixed(2)}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <details>
        <summary>Fixture provenance</summary>
        <dl>
          <div><dt>Dataset split</dt><dd>{current.dataset.split.replaceAll('_', ' ')}</dd></div>
          <div><dt>Dataset version</dt><dd>{current.dataset.version ?? 'Not recorded separately'}</dd></div>
          <div><dt>Dataset SHA-256</dt><dd><code>{current.dataset.sha256}</code></dd></div>
          <div><dt>Protocol SHA-256</dt><dd><code>{current.protocol_sha256}</code></dd></div>
          <div><dt>Source fingerprints</dt><dd>{current.source_fingerprints.count} files</dd></div>
          <div><dt>Source-map SHA-256</dt><dd><code>{current.source_fingerprints.map_sha256}</code></dd></div>
          <div><dt>Reproducibility</dt><dd>Verified offline · {current.replay.report_hashes_matched} report content hashes matched in a clean environment</dd></div>
        </dl>
      </details>
    </section>

    <section className="card" aria-labelledby="other-experiments">
      <h2 id="other-experiments">Historical and planned evaluations</h2>
      <h3>Historical offline experiment — {protocolLabel(historical.protocol_version)}</h3>
      <p>Offline fixtures ({historical.execution_mode}). B1 and B4 used fused BM25 and dense document ranking without PrimeKG.</p>
      <details>
        <summary>Historical fixture provenance</summary>
        <p>Experiment ID: <code>{historical.experiment_id}</code></p>
        <p>Dataset SHA-256: <code>{historical.dataset_sha256}</code></p>
        <p>Protocol SHA-256: <code>{historical.protocol_sha256}</code></p>
      </details>
      <h3>Historical Stage A live connectivity pilot</h3>
      <p>{protocolLabel(stageA.protocol_version)} · {stageA.arm} · {stageA.case_id} · {stageA.model} · {stageA.provider_requests} Gemini request · report {stageA.report_status}.</p>
      <p>Stage A used the earlier fused document ranking. Live verification of corrected BM25 is pending.</p>
      <details>
        <summary>Stage A provenance</summary>
        <p>Execution mode: {stageA.execution_mode}</p>
        <p>Experiment ID: <code>{stageA.experiment_id}</code></p>
      </details>
      <h3>Stage B development pilot</h3>
      <p>Proposed. Execution awaits separate authorization.</p>
      <h3>Formal held-out clinical evaluation</h3>
      <p>Pending. Clinical accuracy, diagnostic performance, hallucination reduction and clinical benefit remain unmeasured.</p>
    </section>
  </>
}
