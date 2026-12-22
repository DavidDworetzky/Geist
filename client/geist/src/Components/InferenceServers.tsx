import React, { useState } from 'react';
import useUserSettings from '../Hooks/useUserSettings';
import { LocalArtifact } from '../Hooks/useLocalArtifacts';

const base = '/api/v1/inference-hosts';
type Peer = { host: string; port: number; name: string };
type Device = Pick<Peer, 'host' | 'name'>;

async function request(path: string, body?: object) {
  const response = await fetch(base + path, body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
  } : {});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed');
  return data;
}

export default function InferenceServers() {
  const [expanded, setExpanded] = useState(false);
  return expanded ? <InferenceControls /> : <button type="button" onClick={() => setExpanded(true)}>Inference servers</button>;
}

function InferenceControls() {
  const { updateSettings } = useUserSettings();
  const [interfaces, setInterfaces] = useState<string[]>([]);
  const [models, setModels] = useState<LocalArtifact[]>([]);
  const [bind, setBind] = useState('');
  const [model, setModel] = useState('');
  const [peers, setPeers] = useState<Peer[]>([]);
  const [host, setHost] = useState('');
  const [port, setPort] = useState(8443);
  const [inspection, setInspection] = useState<{ fingerprint: string; identity?: string }>();
  const [tailscale, setTailscale] = useState(false);
  const [local, setLocal] = useState<Device>();
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);

  async function act(action: () => Promise<void>) {
    setBusy(true);
    setMessage('');
    try { await action(); }
    catch (error) { setMessage(error instanceof Error ? error.message : 'Connection failed'); }
    finally { setBusy(false); }
  }

  React.useEffect(() => {
    let mounted = true;
    async function loadInventory() {
      const [ips, inventory, status] = await Promise.all([
        request('/interfaces'), fetch('/api/v1/models/local/artifacts').then(r => r.json()), request('/status')
      ]);
      const installed = (inventory.artifacts as LocalArtifact[]).filter(m => m.status === 'installed' && m.supported !== false);
      if (!mounted) return;
      setModels(installed);
      setModel(installed[0]?.id || '');
      setInterfaces(ips);
      setBind(ips.find((ip: string) => !ip.startsWith('127.')) || ips[0]);
      setMessage(status.error || '');
    }
    void loadInventory().catch(error => { if (mounted) setMessage(String(error)); });
    return () => { mounted = false; };
  }, []);

  function selectAddress(address: string) {
    setHost(address);
    setInspection(undefined);
    setMessage('');
  }

  function changeNetwork(enabled: boolean) {
    setTailscale(enabled);
    selectAddress('');
    if (enabled) refreshDevices();
    else {
      setLocal(undefined);
      setPeers([]);
    }
  }

  function refreshDevices() {
    setLocal(undefined);
    setPeers([]);
    setInspection(undefined);
    void act(async () => {
      const devices = await request('/tailscale');
      setLocal(devices.local);
      setPeers(devices.peers.map((peer: Device) => ({ ...peer, port: 8443 })));
    });
  }

  const target = { host, port, ...(tailscale ? { tailscale: true } : {}) };
  async function start() {
    await request('/start', tailscale ? { host: local?.host, model, tailscale: true } : { host: bind, model });
    setMessage('Switching to inference hosting…');
    for (let attempt = 0; attempt < 240; attempt++) {
      await new Promise(resolve => setTimeout(resolve, 500));
      try {
        const status = await request('/status');
        if (status.state !== 'normal') { window.location.assign('/'); return; }
        if (status.error) { setMessage(status.error); return; }
      } catch { /* The loopback listener switches applications on the same port. */ }
    }
    setMessage('Hosting did not become ready.');
  }

  async function pair() {
    if (!inspection) return;
    const result = await request('/pair', { ...target, ...inspection });
    if (result.status === 'pending') {
      setMessage('Approve client code ' + result.code + ' on the host, then select Confirm pairing again.');
      return;
    }
    await updateSettings({ default_agent_type: 'online', default_online_provider: result.provider,
                           default_online_model: result.model });
    window.location.reload();
  }

  return <fieldset disabled={busy}>
    <legend>Inference network</legend>
    <label><input type="checkbox" checked={tailscale}
      onChange={e => changeNetwork(e.target.checked)} /> Tailscale only</label>
    {tailscale && <>
      <button type="button" onClick={refreshDevices}>Refresh devices</button>
      {local && <p>This device · {local.name} · {local.host}</p>}
      <p>Leave the host awake and running. Pair before traveling. Your prompt, included memories
        and tool results go to the selected computer.</p>
    </>}
    <h4>Inference server</h4>
    <label>Installed model <select value={model} onChange={e => setModel(e.target.value)}>
      {models.map(m => <option key={m.id} value={m.id}>{m.display_name}</option>)}</select></label>
    {!tailscale && <label>Network interface <select value={bind} onChange={e => setBind(e.target.value)}>
      {interfaces.map(ip => <option key={ip}>{ip}</option>)}</select></label>}
    <button type="button" disabled={!model || !(tailscale ? local : bind)} onClick={() => void act(start)}>Start hosting</button>
    <h4>{tailscale ? 'Choose a Tailscale device to inspect' : 'Nearby inference servers'}</h4>
    {!tailscale && <button type="button" onClick={() => void act(async () => { const found = await request('/nearby');
      setPeers(found); if (!found.length) setMessage('No nearby servers found. Enter a host address below.'); })}>Find servers</button>}
    {peers.map(p => <button type="button" key={p.host + ':' + p.port} onClick={() => {
      selectAddress(p.host); setPort(p.port);
    }}>{p.name} · {p.host}:{p.port}</button>)}
    <label>{tailscale ? 'Tailscale IP or MagicDNS name' : 'Host address'} <input value={host} onChange={e => selectAddress(e.target.value)} /></label>
    <label>Port <input type="number" value={port} onChange={e => {
      setPort(Number(e.target.value)); setInspection(undefined); setMessage('');
    }} /></label>
    <button type="button" disabled={!host || (tailscale && !local)} onClick={() => void act(async () => {
      setInspection(undefined);
      const { fingerprint, identity } = await request('/inspect', target);
      if (fingerprint) setInspection({ fingerprint, identity });
    })}>Inspect host</button>
    {inspection && <><p>Compare this fingerprint with the host before pairing.</p>
      <code>{inspection.fingerprint}</code><button type="button" onClick={() => void act(pair)}>Confirm pairing</button></>}
    <p role="status">{message}</p>
  </fieldset>;
}
