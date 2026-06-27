import type { AgentRunResponse, TriageResponse } from "./types";

// In production the React bundle is served by the FastAPI app itself, so the API
// lives at the same origin — call it with a relative path. In dev, default to the
// local backend (override with VITE_API_BASE, e.g. http://localhost:8001).
const API_BASE =
  import.meta.env.VITE_API_BASE ?? (import.meta.env.PROD ? "" : "http://localhost:8000");

export async function triage(
  message: string,
  patientName?: string,
): Promise<TriageResponse> {
  const res = await fetch(`${API_BASE}/triage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, patient_name: patientName || null }),
  });
  if (!res.ok) {
    throw new Error(`Triage failed (${res.status})`);
  }
  return res.json();
}

export async function resolve(message: string): Promise<AgentRunResponse> {
  const res = await fetch(`${API_BASE}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
  if (!res.ok) {
    throw new Error(`Agent failed (${res.status})`);
  }
  return res.json();
}
