import React, { useEffect, useState } from 'react';

type Measures = {
  routine_id: number | null;
  turns: number;
  tools: number;
  duration_ms: number;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_microusd: number | null;
};
type DailyTotal = Measures & { day: string; runs: number };
type Execution = Measures & {
  run_id: string;
  model: string | null;
  started_at: string;
  outcome: string;
  stop_reason: string | null;
};
type Report = { groups: DailyTotal[]; runs: Execution[]; next: number | null };

const dayAt = (daysAgo: number) => new Date(Date.now() - daysAgo * 86400000).toISOString().slice(0, 10);
const taskLabel = (id: number | null) => id ? 'Routine #' + id : 'Chat';
const measured = (value: number | null) => value === null ? 'Unknown' : value.toLocaleString();
const usd = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 6 });

function Cells({ values }: { values: Measures }) {
  return <>
    <td>{values.turns}</td><td>{values.tools}</td>
    <td>{measured(values.input_tokens)}</td><td>{measured(values.output_tokens)}</td>
    <td>{(values.duration_ms / 1000).toFixed(1)} s</td>
    <td>{values.cost_microusd === null ? 'Unknown' : usd.format(values.cost_microusd / 1000000)}</td>
  </>;
}

function Headings() {
  return <>
    <th scope="col">Turns</th><th scope="col">Tools</th><th scope="col">Input tokens</th>
    <th scope="col">Output tokens</th><th scope="col">Time</th><th scope="col">Cost</th>
  </>;
}

export default function UsageReport() {
  const [filter, setFilter] = useState({ start: dayAt(29), end: dayAt(0), task: '' });
  const [query, setQuery] = useState(filter);
  const [offset, setOffset] = useState(0);
  const [report, setReport] = useState<Report>();
  const [error, setError] = useState('');
  const [daily, setDaily] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    const load = async () => {
      setReport(undefined);
      setError('');
      try {
        const { start, end, task } = query;
        const params = new URLSearchParams({ start, end, offset: String(offset), limit: '25' });
        if (task) params.set('routine_id', task);
        const response = await fetch('/api/v1/activity/usage?' + params, { signal: controller.signal });
        if (response.status === 422) {
          setError('Choose up to 366 UTC days and a valid routine number.');
          return;
        }
        if (!response.ok) throw new Error();
        const data = await response.json();
        if (!controller.signal.aborted) setReport(data);
      } catch {
        if (!controller.signal.aborted) setError('Could not load local usage. Try again.');
      }
    };
    void load();
    return () => controller.abort();
  }, [offset, query]);

  return <div>
    <form className="activity-actions" onSubmit={event => { event.preventDefault(); setOffset(0); setQuery({ ...filter }); }}>
      <label>From <input required type="date" value={filter.start} onChange={e => setFilter({ ...filter, start: e.target.value })} /></label>
      <label>Through <input required type="date" min={filter.start} value={filter.end} onChange={e => setFilter({ ...filter, end: e.target.value })} /></label>
      <label>Routine # <input type="number" min="1" step="1" placeholder="All" value={filter.task} onChange={e => setFilter({ ...filter, task: e.target.value })} /></label>
      <button className="button" type="submit">Apply</button>
    </form>
    <div className="activity-actions">
      <h2>{daily ? 'Daily totals' : 'Individual runs'}</h2>
      <button className="button button-secondary" onClick={() => { setDaily(!daily); setOffset(0); }}>
        {daily ? 'View individual runs' : 'View daily totals'}
      </button>
    </div>
    <p>Dates use UTC. A total is unknown when any run lacks that measurement. Costs use amounts reported by the provider.</p>
    {error && <p role="alert">{error}</p>}
    {!report && !error && <p role="status">Calculating usage…</p>}
    {report && !report.groups.length && <p>No runs match these filters.</p>}
    {report && !!report.groups.length && <div className="activity-table">
      {daily ? <table aria-label="Daily usage">
        <thead><tr><th scope="col">Date</th><th scope="col">Task</th><th scope="col">Runs</th><Headings /></tr></thead>
        <tbody>{report.groups.map(row =>
          <tr key={row.day + '-' + row.routine_id}>
            <td>{row.day}</td><td>{taskLabel(row.routine_id)}</td><td>{row.runs}</td><Cells values={row} />
          </tr>)}</tbody>
      </table> : <table aria-label="Run usage">
        <thead><tr><th scope="col">Started</th><th scope="col">Task / Model</th><th scope="col">Outcome</th><Headings /></tr></thead>
        <tbody>{report.runs.map(row =>
          <tr key={row.run_id}>
            <td>{new Date(row.started_at).toISOString().slice(0, 19).replace('T', ' ')}</td>
            <td>{taskLabel(row.routine_id)}<small>{row.model || 'Unknown model'}</small></td>
            <td>{row.outcome}<small>{row.stop_reason?.replace(/_/g, ' ')}</small></td>
            <Cells values={row} />
          </tr>)}</tbody>
      </table>}
    </div>}
    {!daily && report && <div className="activity-actions">
      {offset > 0 && <button className="button button-secondary" onClick={() => setOffset(Math.max(0, offset - 25))}>Newer runs</button>}
      {report.next !== null && <button className="button button-secondary" onClick={() => setOffset(Number(report.next))}>Older runs</button>}
    </div>}
  </div>;
}
