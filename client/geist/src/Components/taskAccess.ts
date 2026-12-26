import { useEffect, useState } from 'react';

type Connection = { id: number; label: string; version: string };

export type Scope = 'inherit' | 'selected' | 'none';

export function scope(items?: unknown[] | null): Scope {
  return !items ? 'inherit' : items.length ? 'selected' : 'none';
}

export function emailList(text: string): string[] {
  return Array.from(new Set(text.toLowerCase().split(/[,;\s]+/).filter(Boolean)));
}

export function validEmailList(names: string[]): boolean {
  return names.length > 0 && names.length <= 128 &&
    names.every(name => name.length <= 320 && /^[^@<>]+@[^@<>]+$/.test(name));
}

export function useConnectedAccounts() {
  const [accounts, setAccounts] = useState<Connection[]>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    // List configured connections without contacting their servers.
    void fetch('/api/v1/mcp/servers', { signal }).then(async response => {
      if (!response.ok) throw new Error();
      const servers = await response.json();
      if (!Array.isArray(servers)) throw new Error();
      if (signal.aborted) return;
      setAccounts(servers.filter(row => row.enabled && Number.isSafeInteger(row.mcp_server_id)
        && row.mcp_server_id > 0 && typeof row.name === 'string')
        .map(row => ({
          id: row.mcp_server_id,
          label: row.account_label ? row.name + ' · ' + row.account_label : row.name,
          version: typeof row.update_date === 'string' ? row.update_date : '',
        })));
    }).catch(() => { if (!signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, []);
  return { accounts, failed };
}
