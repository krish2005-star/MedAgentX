import type {components} from './portal-contracts'

// Report outcomes are derived from the generated portal OpenAPI contract.
// `failed` and `interrupted` are the portal store's operational terminal states.
type ReportStatus=components['schemas']['ClinicalReport']['status']
export type PortalAssessmentTerminalState=ReportStatus|'failed'|'interrupted'

export const portalAssessmentTerminalStates=[
  'complete','partial','degraded','failed_upstream','validation_failed','failed','interrupted',
] as const satisfies readonly PortalAssessmentTerminalState[]

export function isPortalAssessmentTerminal(state:string):state is PortalAssessmentTerminalState {
  return (portalAssessmentTerminalStates as readonly string[]).includes(state)
}
