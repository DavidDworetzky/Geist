export interface RoutineAccount {
  id: number;
  version: string;
}

export interface RoutineAccess {
  profile: 'workspace' | 'read_only';
  accounts: RoutineAccount[] | null;
  recipients: string[] | null;
}

export interface Routine {
  routine_id: number;
  name: string;
  prompt: string;
  interval_minutes: number;
  cron_expression?: string | null;
  timezone?: string;
  run_at?: string | null;
  repeat_count?: number | null;
  scheduled_count?: number;
  missed_policy?: 'latest' | 'skip';
  agent_type?: 'local' | 'online' | null;
  model?: string | null;
  enabled: boolean;
  last_run_at: string | null;
  next_run_at: string | null;
  run_once_requested?: boolean;
  scheduled_resume_at?: string | null;
  last_status?: string | null;
  last_error?: string | null;
  scheduler_blocked?: boolean;
  approval_status?: 'pending' | 'approved';
  skill_id?: string | null;
  skill_revision?: number | null;
  page_url?: string | null;
  source_revision?: number;
  predecessor_routine_id?: number | null;
  max_turns?: number;
  max_tool_calls?: number;
  timeout_seconds?: number;
  allowed_tools?: string[] | null;
  access?: RoutineAccess | null;
}

export interface RoutineRun {
  run_id: number;
  routine_id: number;
  trigger_type: string;
  scheduled_for: string;
  started_at: string;
  finished_at: string | null;
  status: string;
  error: string | null;
  chat_id: number | null;
  chat_url: string | null;
  skill_id?: string | null;
  skill_revision?: number | null;
  missed_from?: string | null;
  missed_through?: string | null;
}

export interface SchedulerHealth {
  enabled: boolean;
  running: boolean;
  paused: boolean;
  draining: boolean;
  blocked: boolean;
  healthy: boolean;
  active_run_id: number | null;
  next_due_at: string | null;
  last_poll_at: string | null;
}

export async function requestRoutine<T>(
  path: string,
  method: 'POST' | 'PUT' | 'DELETE' | 'GET' = 'GET',
  body?: unknown,
  signal?: AbortSignal
): Promise<T> {
  const response = await fetch('/api/v1/routines/' + path, {
    method,
    signal,
    ...(body !== undefined ? {
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    } : {}),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const message = Array.isArray(payload?.detail) ? payload.detail[0]?.msg : payload?.detail;
    throw new Error(typeof message === 'string' ? message : 'Could not update routines. Try again.');
  }
  return response.json();
}

export function localTimeZone(): string {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
}

export function formatTimestamp(value: string): string {
  return new Date(value).toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
    timeZoneName: 'short',
  });
}

export function normalNextRun(routine: Routine): string | null {
  return routine.run_once_requested ? routine.scheduled_resume_at ?? null : routine.next_run_at;
}
