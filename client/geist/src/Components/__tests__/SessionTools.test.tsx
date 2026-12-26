import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import SessionTools from '../SessionTools';
import { QueuedTurn, SessionState } from '../sessionApi';

const original = global.fetch;
const root = '/api/v1/sessions/55';
const props = {
  chatId: 55, running: false, model: 'Synthetic local', unsent: false,
  turns: [
    { user: '--- File: hidden content\n\nUser Query: Earlier', ai: 'first', turn_id: 'unique' },
    { user: 'Latest', ai: 'second', run_id: 'second' },
  ],
  first: 20, loadingEarlier: false,
  onBranch: jest.fn(), onHistoryChange: jest.fn(),
};

const empty: SessionState = {
  branch: null, interrupted: null, items: [],
  context: { budget: null, keep_recent: null, excluded: [] },
};

const baseItem: QueuedTurn = {
  id: 'queued', prompt: 'A queued task', status: 'queued', reason: null, completed: 0,
  retries: 0, run_id: null, interval_seconds: null, expires_at: '2026-10-01T09:00:00Z',
  due_at: '2026-10-01T08:00:00Z', updated_at: '2026-10-01T08:00:00Z',
};

const response = (body: unknown, status = 200) => ({
  ok: status < 400, json: async () => body, status,
} as Response);

function setup(initial: SessionState = empty, overrides = {}) {
  let state = initial;
  const writes: Array<[string, string, unknown]> = [];
  const request = jest.fn(async (url: RequestInfo | URL, options?: RequestInit) => {
    const path = String(url);
    if (path === root && options?.method === 'GET') return response(state);
    const body = options?.body ? JSON.parse(String(options.body)) : null;
    if (path.endsWith('/context/preview')) {
      return response({
        digest: 'preview-' + body.budget,
        summary: 'Saved excerpt', retained: [22], history_chars: 30100, used: 700, base_prompt_chars: 164,
        sources: { recent: 100, decisions: 200, goal: 100, summary: 300 },
      });
    }
    writes.push([options?.method ?? 'GET', path, body]);
    if (path.endsWith('/branch')) return response({ chat_id: 77, draft: 'Earlier' });
    if (path.endsWith('/queue')) {
      state = { ...state, items: [{ ...baseItem, prompt: body.prompt, interval_seconds: body.interval_seconds }] };
    }
    if (path.endsWith('/review')) state = { ...state, interrupted: null };
    if (options?.method === 'DELETE') {
      state = { ...state, items: state.items.filter(item => !path.endsWith(item.id)) };
    }
    return response({}, 204);
  });
  global.fetch = request;
  const view = render(<SessionTools {...props} {...overrides} />);
  fireEvent.click(screen.getByRole('button', { name: 'Session' }));
  return { writes, request, view, replace: (next: SessionState) => { state = next; } };
}

afterEach(() => {
  global.fetch = original;
  jest.clearAllMocks();
});

test('queue during active work, require expiry and stop all future repeats', async () => {
  const { writes } = setup(empty, { running: true, composerText: '/btw never persist this' });
  const prompt = await screen.findByLabelText('Background prompt');
  expect(screen.queryByText('Copy composer text')).toBeNull();
  fireEvent.change(prompt, { target: { value: '/side private' } });
  expect(screen.getByText('Queue prompt')).toBeDisabled();
  fireEvent.change(prompt, { target: { value: 'Later' } });
  fireEvent.change(screen.getByLabelText('Repeat'), { target: { value: '300' } });
  fireEvent.change(screen.getByLabelText('Expire after'), { target: { value: '300' } });
  expect(screen.getByText('Start repeating prompt')).toBeDisabled();
  fireEvent.change(screen.getByLabelText('Expire after'), { target: { value: '900' } });
  fireEvent.click(screen.getByText('Start repeating prompt'));
  fireEvent.click(await screen.findByText('Stop repeat'));
  await waitFor(() => expect(screen.queryByText('Stop repeat')).toBeNull());
  expect(writes).toEqual([
    ['POST', root + '/queue', { prompt: 'Later', interval_seconds: 300, expires_in: 900 }],
    ['DELETE', root + '/queue/queued', null],
  ]);
});

test('waiting is visible, cancellable and not a reorderable task', async () => {
  const { writes } = setup({ ...empty, items: [
    { ...baseItem, status: 'waiting', id: 'offline', retries: 3 }, baseItem,
    { ...baseItem, id: 'second', prompt: 'Another' },
  ] });
  const waiting = (await screen.findAllByRole('listitem'))[0];
  expect(waiting).toHaveTextContent('Waiting for connection');
  expect(within(waiting).queryByText('Move up')).toBeNull();
  expect(waiting).toHaveTextContent('Retry 3');
  fireEvent.click(within(waiting).getByText('Cancel wait'));
  await waitFor(() => expect(screen.queryByText('Cancel wait')).toBeNull());
  const second = screen.getAllByRole('listitem')[1];
  expect(second).toHaveTextContent('Another');
  fireEvent.click(within(second).getByText('Move up'));
  expect(writes).toEqual([
    ['DELETE', root + '/queue/offline', null],
    ['POST', root + '/queue/second/move', { direction: 'up' }],
  ]);
});

test('review acknowledges the precise interrupted run and never replays it', async () => {
  const { writes } = setup({ ...empty, interrupted: { kind: 'action', run_id: 'uncertain' } });
  expect(await screen.findByRole('alert')).toHaveTextContent('may already have happened');
  fireEvent.click(screen.getByText('I checked the outcome'));
  expect(await screen.findByRole('status')).toHaveTextContent('Review recorded');
  expect(writes).toEqual([['POST', root + '/review', { run_id: 'uncertain' }]]);
});

test('edit uses the full transcript index and returns a private unsent draft', async () => {
  const { writes } = setup();
  await screen.findByLabelText('Background prompt');
  fireEvent.click(screen.getByText('Branch'));
  fireEvent.change(screen.getByLabelText('Branch point'), { target: { value: 21 } });
  expect(screen.queryByText(/hidden content/)).toBeNull();
  fireEvent.click(screen.getByText('Edit prompt in new branch'));
  await waitFor(() => expect(props.onBranch).toHaveBeenCalledWith(77, 'Earlier'));
  expect(writes).toEqual([['POST', root + '/branch', { mode: 'edit', position: 21, turn_id: 'unique' }]]);
});

test('measure on demand, prepare later edits and only apply a matching preview', async () => {
  const { writes, request } = setup();
  await screen.findByLabelText('Background prompt');
  fireEvent.click(screen.getByText('Context'));
  expect(request).toHaveBeenCalledTimes(1);
  expect(screen.queryByText('Apply history budget')).toBeNull();
  fireEvent.click(screen.getByText('Preview compression'));
  expect(await screen.findByText('Saved excerpt')).toBeVisible();
  expect(screen.getByText('Pending decisions and tools')).toBeInTheDocument();
  fireEvent.click(screen.getByText(/Exclude turns from/));
  fireEvent.click(screen.getByLabelText('Exclude turn 21'));
  fireEvent.change(screen.getByLabelText('Character limit'), { target: { value: 2000 } });
  expect(screen.queryByText('Apply history budget')).toBeNull();
  expect(writes).toHaveLength(0);
  const apply = await screen.findByText('Apply history budget', {}, { timeout: 2500 });
  fireEvent.click(apply);
  expect(writes).toEqual([['PUT', root + '/context', {
    digest: 'preview-2000', budget: 2000, keep_recent: 3, excluded: [21],
  }]]);
});

test('refreshes the transcript when a background result becomes durable', async () => {
  const { replace } = setup({ ...empty, items: [baseItem] });
  await screen.findByText('A queued task');
  replace({ ...empty, items: [{ ...baseItem, status: 'completed', completed: 1 }] });
  fireEvent.click(screen.getByRole('button', { name: 'Close Session tools' }));
  await waitFor(() => expect(props.onHistoryChange).toHaveBeenCalledTimes(1), { timeout: 2000 });
});
