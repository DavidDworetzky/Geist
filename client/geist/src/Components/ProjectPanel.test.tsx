import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ProjectPanel from './ProjectPanel';

const original = global.fetch;
const url = '/api/v1/workspace/projects/7';
const reply = (data: unknown, ok = true) => Promise.resolve({ ok, json: async () => data } as Response);
const guidance = {
  directory: '', files: [{ path: 'AGENTS.md', text: 'Root rule', omitted: 30 }],
  trusted: false, revision: 'preview', last_used: [], skipped: [],
};
const job = { handle: 'abc', state: 'running', elapsed_seconds: 2, lifetime_seconds: 60, exit_code: null };
const project = {
  workspace_root: '/demo', root_key: 'root', source: 'chat', backend: 'local',
  guidance, paths: ['a.txt', 'b.txt'], retain: 3,
  checkpoints: [{ id: 'snap', active: false, created_at: '2026-12-20T12:00:00Z' }],
  processes: [job],
};

async function mount(handler: (path: string, method: string, body: unknown) => Promise<Response>) {
  const fetcher = jest.fn((target: RequestInfo | URL, init?: RequestInit) => {
    const path = String(target);
    if (path.startsWith('/agent/chat_sessions/')) return reply([
      { chat_id: 7, chat_history: [{ user: 'Example chat' }] },
      { chat_id: 8, chat_history: [{ user: 'Next chat' }] },
    ]);
    if (path === url) return reply(project);
    return handler(path, init?.method || 'GET', init?.body ? JSON.parse(String(init.body)) : undefined);
  });
  global.fetch = fetcher;
  render(<ProjectPanel />);
  await screen.findByRole('option', { name: /Example chat/ });
  fireEvent.change(screen.getByRole('combobox', { name: 'Saved chat' }), { target: { value: '7' } });
  await screen.findByText('Project instructions');
  return fetcher;
}

afterEach(() => {
  global.fetch = original;
  jest.restoreAllMocks();
});

test('changing folder requires a new review and trust uses the exact preview', async () => {
  const send = jest.fn((path, method) => method === 'GET'
    ? reply({ ...guidance, directory: 'src', revision: 'fresh', files: [{ path: 'src/AGENTS.md', text: 'Use tests', omitted: 0 }] })
    : reply({ detail: 'The project files changed.' }, false));
  await mount(send);
  expect(screen.getByText(/30 characters omitted/)).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Relative folder'), { target: { value: 'src' } });
  expect(screen.queryByText('Trust reviewed files')).not.toBeInTheDocument();
  fireEvent.click(screen.getByText('Review files'));
  await screen.findByText('src/AGENTS.md');
  fireEvent.click(screen.getByText('Trust reviewed files'));
  expect(await screen.findByRole('alert')).toHaveTextContent('The project files changed.');
  expect(send).toHaveBeenCalledWith(url + '/guidance', 'PUT', { directory: 'src', root_key: 'root', revision: 'fresh' });
  fireEvent.change(screen.getByRole('combobox'), { target: { value: '8' } });
  expect(screen.queryByText('src/AGENTS.md')).not.toBeInTheDocument();
  expect(screen.queryByText('Use tests')).not.toBeInTheDocument();
  await screen.findByText(/Set a workspace folder/);
});

test('restore requires reviewed conflict-free selection and confirmation', async () => {
  const confirm = jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  const send = jest.fn(() => reply({ revision: 'impact', files: [
    { path: 'a.txt', status: 'restorable', restore_bytes: 17 },
    { path: 'b.txt', status: 'conflict', restore_bytes: 93 },
  ] }));
  await mount(send);
  fireEvent.click(screen.getByText('Checkpoints'));
  fireEvent.click(screen.getByText('Preview restore'));
  const first = await screen.findByRole('checkbox', { name: /a\.txt/ });
  expect(screen.getByRole('checkbox', { name: /b\.txt/ })).toBeDisabled();
  expect(screen.getByText('Restore selected (0)')).toBeDisabled();
  fireEvent.click(first);
  fireEvent.click(screen.getByText('Restore selected (1)'));
  expect(send).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByText('Restore selected (1)'));
  await screen.findByText(/Restored 1 selected/);
  expect(confirm).toHaveBeenCalledTimes(2);
  expect(send).toHaveBeenLastCalledWith(url + '/checkpoints/snap/restore', 'POST', {
    root_key: 'root', revision: 'impact', paths: ['a.txt'],
  });
});

test('terminal input goes only to a reviewed chat handle after confirmation', async () => {
  jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  const send = jest.fn(() => reply({ ...job, output: 'ready' }));
  await mount(send);
  fireEvent.click(screen.getByText('Terminals'));
  fireEvent.click(screen.getByText('View output'));
  await screen.findByText('ready');
  fireEvent.change(screen.getByLabelText('Process input'), { target: { value: 'sample' } });
  fireEvent.click(screen.getByText('Send line'));
  expect(send).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByText('Send line'));
  await waitFor(() => expect(screen.getByLabelText('Process input')).toHaveValue(''));
  expect(send).toHaveBeenCalledWith(url + '/processes/abc/input', 'POST', {
    text: 'sample\n', eof: false, confirmed: true,
  });
  expect(screen.queryByText('Start process')).not.toBeInTheDocument();
});
