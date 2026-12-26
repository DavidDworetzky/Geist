import { useCallback, useEffect, useRef, useState } from 'react';
import { Connections, Controls, request, secondary } from './connections/api';
import EventControl from './connections/EventControl';
import MessagingControl from './connections/MessagingControl';
import './ConnectionsPanel.css';

export default function ConnectionsPanel() {
  const [state, setState] = useState<Connections | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const pending = useRef<AbortController | null>(null);
  const refresh = useCallback(async (signal: AbortSignal) => {
    const next = await request<Connections>('', signal);
    if (!signal.aborted) setState(next);
  }, []);

  const load = useCallback(() => {
    if (pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    refresh(controller.signal).catch(() => {
      if (!controller.signal.aborted) setError('Connection state is unavailable. Refresh to try again.');
    }).finally(() => {
      if (pending.current === controller) pending.current = null;
    });
  }, [refresh]);

  useEffect(() => {
    load();
    return () => {
      pending.current?.abort();
      pending.current = null;
    };
  }, [load]);

  useEffect(() => {
    if (!state?.inbound && !state?.listening) return;
    const timer = window.setInterval(() => { if (!document.hidden) load(); }, 10000);
    return () => window.clearInterval(timer);
  }, [state?.inbound, state?.listening, load]);

  const act: Controls['act'] = async <T,>(path: string, body?: unknown, done?: (data: T) => void) => {
    if (busy) return;
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    const { signal } = controller;
    setBusy(true);
    setError('');
    try {
      const result = await request<T>(path, signal, body);
      if (!signal.aborted) done?.(result);
    } catch (reason) {
      if (!signal.aborted) setError(reason instanceof Error ? reason.message : 'Could not update the connection.');
    } finally {
      if (!signal.aborted) {
        try {
          await refresh(signal);
        } catch {
          if (!signal.aborted) setError('Connection state is unavailable. Refresh before trying again.');
        } finally {
          if (pending.current === controller) {
            pending.current = null;
            setBusy(false);
          }
        }
      }
    }
  };

  return <section className="settings-section connections" aria-label="Connections" aria-busy={busy}>
    <div className="connections-line">
      <h3>Connections</h3>
      <button type="button" className={secondary} disabled={busy}
        onClick={() => { setError(''); load(); }}>Refresh connections</button>
    </div>
    {error && <p role="alert" className="notice notice-error">{error}</p>}
    {!state && !error && <span role="status">Loading connections…</span>}
    {state && <>
      <MessagingControl state={state} busy={busy} act={act} />
      <EventControl state={state} busy={busy} act={act} />
    </>}
  </section>;
}
