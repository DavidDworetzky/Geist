export type Destination = {
  recipient: string;
  username: string | null;
  thread: number | null;
};

export type Pair = {
  id: string;
  bot: string;
  destination: Destination | null;
  expires_at: number;
  chat_id: number | null;
};

export type Preview = {
  id: string;
  reference: string;
  attachment: boolean;
  destination: Destination;
  expiry: number;
  proof: string;
  text: string;
};

export type Source = {
  id: string;
  sender: string;
  type: string;
  routine_id: number;
  name: string;
  active: boolean;
};

export type Routine = {
  id: number;
  name: string;
  binding: string;
  prompt: string;
  tools: string[] | null;
  max_turns: number;
  max_tools: number;
  access: string;
  recipients: string[] | null;
};

export type Connections = {
  pair: Pair | null;
  paired: boolean;
  inbound: boolean;
  messaging_allowed: boolean;
  error: string | null;
  listening: boolean;
  port: number | null;
  routines: Routine[];
  events: Source[];
  digests: { reference: string; name: string; run_id: number; status: 'sent' | 'unknown' | null }[];
};

export type Controls = {
  state: Connections;
  busy: boolean;
  act: <T = void>(path: string, body?: unknown, done?: (data: T) => void) => void;
};

export const primary = 'button button-primary button-small';
export const secondary = 'button button-secondary button-small';
export const danger = 'button button-danger button-small';

export async function request<T>(path: string, signal: AbortSignal, body?: unknown): Promise<T> {
  const response = await fetch('/api/v1/connections' + path, {
    method: path ? 'POST' : 'GET',
    signal,
    cache: 'no-store',
    ...(body === undefined ? {} : {
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'Could not update connections.');
  }
  return response.status === 204 ? undefined as T : response.json();
}
