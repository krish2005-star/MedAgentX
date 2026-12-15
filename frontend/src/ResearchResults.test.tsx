import {renderToStaticMarkup} from 'react-dom/server'
import {expect, it} from 'vitest'
import {ResearchResults} from './ResearchResults'

const html = renderToStaticMarkup(<ResearchResults/>)
const current = html.split('<section')[1]

it('renders the corrected protocol, identity, mode, and completion metrics together', () => {
  expect(current).toContain('Current corrected offline experiment — draft 0.2')
  expect(current).toContain('95cc8d1fa024400ac9f6662d946046bc20b5af920b106c116bc469f3d8d06f51')
  expect(current).toContain('Offline fixtures (mocked)')
  for (const [label, value] of [
    ['Configurations', 10], ['Bundled development cases', 3],
    ['Completed workflows', 30], ['Completed reports', 30],
    ['Mocked model invocations', 108], ['Gemini requests', 0],
  ]) {
    expect(current).toContain(`<dt>${label}</dt><dd>${value}</dd>`)
  }
})

it('separates document ranking and graph evidence and shows corrected offline latency', () => {
  for (const arm of ['B0', 'B2', 'B2m', 'B3']) {
    expect(current).toContain(`<th scope="row">${arm}</th><td>None</td><td>None</td>`)
  }
  for (const arm of ['B1', 'B4']) {
    expect(current).toContain(`<th scope="row">${arm}</th><td>BM25</td><td>None</td>`)
  }
  for (const arm of ['B5', 'B6', 'B7', 'B8']) {
    expect(current).toContain(`<th scope="row">${arm}</th><td>BM25 + dense (RRF)</td><td>PrimeKG</td>`)
  }
  expect(current).toContain('<th scope="row">B1</th><td>BM25</td><td>None</td><td>3</td><td>3</td><td>2.89</td>')
  expect(current).toContain('61 files')
  expect(current).toContain('Verified offline · 30 report content hashes matched')
})

it('separates historical offline, historical live, and pending clinical outcomes', () => {
  expect(current).not.toContain('dfff3749175e4bb221e1bb4d66b875130a7d554732cf0e0761f826b4fa20b2e8')
  expect(html).toContain('Historical offline experiment — draft 0.1')
  expect(html).toContain('dfff3749175e4bb221e1bb4d66b875130a7d554732cf0e0761f826b4fa20b2e8')
  expect(html).toContain('Historical Stage A live connectivity pilot')
  expect(html).toContain('454f5a774ceff1ed49ddd8bf560e330e4a861837a9fc7667d3839d5e8ebb3608')
  expect(html).toContain('Live verification of corrected BM25 is pending.')
  expect(html).toContain('Stage B development pilot')
  expect(html).toContain('Clinical accuracy, diagnostic performance, hallucination reduction and clinical benefit remain unmeasured.')
})
