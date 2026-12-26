import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import Activity from './Activity';
import Settings from './Settings';
import { UserSettingsProvider } from './Hooks/useUserSettings';

const ref = 'a'.repeat(32);
const item = { name: 'Release review', reference: ref, status: 'succeeded', attempt: 4,
  kind: 'result', finished_at: '2026-12-12T18:25:00Z', trigger: 'manual', chat_id: 42,
  read: false, notification: 'uncertain', output: 'A still-private result' };
const original = global.fetch;
const json = (data: unknown, ok = true) => Promise.resolve({ ok, json: () => Promise.resolve(data) } as Response);

function open(path = '/activity') {
  return render(<MemoryRouter initialEntries={[path]}>
    <Routes><Route path="/activity/:reference?" element={<Activity />} /></Routes>
  </MemoryRouter>);
}

afterEach(() => { global.fetch = original; });

test('Manage routines opens the independent editor without unrelated workspace actions', async () => {
  const settings = { default_agent_type: 'local', default_local_model: 'example', ui_preferences: {},
    agent_permissions: { mode: 'default', always_allow: [] }, default_file_archives: [] };
  global.fetch = jest.fn(url => {
    if (String(url).includes('activity/inbox')) return json({ items: [item], next: null });
    if (String(url).includes('user-settings')) return json(settings);
    if (String(url).includes('scheduler/health')) return json({ version: 1, enabled: true, running: true });
    return json([]);
  });
  render(<MemoryRouter initialEntries={['/activity']}>
    <Routes>
      <Route path="/activity" element={<Activity />} />
      <Route path="/settings" element={<UserSettingsProvider><Settings /></UserSettingsProvider>} />
    </Routes>
  </MemoryRouter>);
  await screen.findByText(item.name);
  fireEvent.click(screen.getByRole('link', { name: 'Manage routines' }));
  expect(await screen.findByRole('heading', { name: 'Scheduled Routines' })).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Reset to Defaults' })).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Save Changes' })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('tab', { name: 'General' }));
  expect(await screen.findByRole('button', { name: 'Save Changes' })).toBeInTheDocument();
});

test.each([['baseline', 'Page baseline saved'], ['unchanged', 'No page changes']])(
  'explains a %s check without suggesting another delivery', async (page, label) => {
    const check = { ...item, notification: 'silent', output: null, chat_id: null, page_status: page };
    global.fetch = jest.fn(() => json(check));
    open('/activity/' + ref);
    expect(await screen.findByText(label)).toBeInTheDocument();
    expect(screen.getByText(/No model or desktop notification was needed/)).toBeInTheDocument();
    expect(screen.queryByText('Retry notification only')).not.toBeInTheDocument();
  }
);

test('shows summaries first and lets the user include silent checks', async () => {
  global.fetch = jest.fn(url => {
    const check = { ...item, name: 'Last check', page_status: 'unchanged', notification: 'silent' };
    return json({ items: String(url).includes('include_checks=false') ? [item] : [check, item], next: null });
  });
  open();
  expect(await screen.findByText(item.name)).toBeInTheDocument();
  expect(screen.queryByText('No page changes')).toBeNull();
  fireEvent.change(screen.getByRole('combobox', { name: /Show/ }), { target: { value: 'all' } });
  expect(await screen.findByText('No page changes')).toBeInTheDocument();
});

test.each(['timed_out', 'cancelled'])('checks for a late %s conversation without retrying', async status => {
  const interrupted = { ...item, status, kind: 'failure', read: true, chat_id: null, output: null };
  const calls = jest.fn()
    .mockImplementationOnce(() => json(interrupted))
    .mockImplementationOnce(() => json({ ...interrupted, chat_id: 81 }));
  global.fetch = calls;
  open('/activity/' + ref);
  fireEvent.click(await screen.findByRole('button', { name: 'Check for conversation' }));
  expect(await screen.findByRole('link', { name: 'Open conversation' })).toHaveAttribute('href', '/chat/81');
  expect(calls).toHaveBeenCalledTimes(2);
  for (const [url, options] of calls.mock.calls) {
    expect(url).toBe('/api/v1/activity/inbox/' + ref);
    expect(options.method ?? 'GET').toBe('GET');
  }
});

test('opens a fresh result and retries only the delivery', async () => {
  const calls = jest.fn((url: RequestInfo | URL, init?: RequestInit) => {
    if (String(url).endsWith(ref)) return json(item);
    if (init?.method === 'POST') return json({});
    return json({ items: [item], next: null });
  });
  global.fetch = calls;
  open();
  fireEvent.click(await screen.findByText('Release review'));
  expect(await screen.findByText(item.output)).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'Open conversation' })).toHaveAttribute('href', '/chat/42');
  expect(screen.getByText(/Delivery unconfirmed/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Retry notification only' }));
  expect(await screen.findByText(/Waiting for desktop/)).toBeInTheDocument();
  const writes = calls.mock.calls.filter(([, options]) => options?.method === 'POST');
  expect(writes.map(([url]) => url)).toEqual(['/api/v1/activity/inbox/' + ref + '/read', '/api/v1/activity/inbox/' + ref + '/retry']);
  expect(writes[1][1]?.body).toBe('{"attempt":4}');
});

test('does not fetch arbitrary paths from a malformed result link', async () => {
  global.fetch = jest.fn();
  open('/activity/other');
  expect(await screen.findByRole('alert')).toHaveTextContent('Invalid result link');
  expect(global.fetch).not.toHaveBeenCalled();
});

test('a stale notification cannot open a deleted chat', async () => {
  global.fetch = jest.fn(() => json({}, false));
  open('/activity/' + ref);
  expect(await screen.findByRole('alert')).toBeInTheDocument();
  expect(screen.queryByText('Open conversation')).toBeNull();
});

test('usage distinguishes unknown price from zero and displays the actual stop reason', async () => {
  const totals = { routine_id: 5, day: '2026-12-24', runs: 1, input_tokens: 12,
    output_tokens: 100, duration_ms: 2200, cost_microusd: null, tools: 0, turns: 2 };
  const run = { ...totals, run_id: 'x', started_at: '2026-12-24T00:00:00Z', model: 'Demo',
    stop_reason: 'turn_limit', outcome: 'failed', cost_microusd: 0 };
  global.fetch = jest.fn(url => String(url).includes('usage')
    ? json({ runs: [run], groups: [totals], next: null }) : json({ items: [], next: null }));
  open();
  fireEvent.click(screen.getByText('Usage'));
  expect(await screen.findByText('Unknown')).toBeInTheDocument();
  expect(screen.getByText('Routine #5')).toBeInTheDocument();
  fireEvent.click(screen.getByText('View individual runs'));
  expect(await screen.findByText('turn limit')).toBeInTheDocument();
  expect(screen.getByText('$0.00')).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Routine #'), { target: { value: '5' } });
  fireEvent.click(screen.getByText('Apply'));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(expect.stringContaining('routine_id=5'), expect.anything()));
});
