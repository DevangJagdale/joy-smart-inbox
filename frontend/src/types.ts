export type Category =
  | "clinical"
  | "prescription_refill"
  | "billing"
  | "scheduling"
  | "administrative"
  | "other";

export type Urgency = "emergency" | "urgent" | "routine";

export interface TriageResult {
  category: Category;
  urgency: Urgency;
  requires_clinician_review: boolean;
  summary: string;
  red_flags: string[];
  suggested_reply: string;
}

export interface TriageResponse {
  result: TriageResult;
  model: string;
  guardrail_triggered: boolean;
  demo_mode: boolean;
}

export interface AgentResolution {
  category: Category;
  urgency: Urgency;
  requires_clinician_review: boolean;
  action_taken: string;
  reply_to_patient: string;
  summary: string;
}

export type TraceKind =
  | "thinking"
  | "tool_call"
  | "tool_result"
  | "safety"
  | "finish";

export interface TraceStep {
  kind: TraceKind;
  label: string;
  detail: string;
}

export interface GuardrailFinding {
  name: string;
  phase: "input" | "output";
  passed: boolean;
  action: "allow" | "flag" | "block";
  severity: "low" | "medium" | "high";
  detail: string;
}

export type GovernanceStatus =
  | "auto_send"
  | "needs_human_approval"
  | "escalated"
  | "blocked";

export interface GovernanceReport {
  status: GovernanceStatus;
  reply_withheld: boolean;
  policy_version: string;
  audit_id: string;
  findings: GuardrailFinding[];
}

export interface AgentRunResponse {
  resolution: AgentResolution;
  trace: TraceStep[];
  steps: number;
  model: string;
  demo_mode: boolean;
  guardrail_triggered: boolean;
  governance: GovernanceReport;
}
