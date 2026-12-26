import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ConnectionsPanel from '../ConnectionsPanel';
import { Connections } from '../connections/api';

const root = '/api/v1/connections';
const original = global.fetch;
const target = { recipient: '77', username: 'recipient', thread: 9 };
const pair = { id: 'pair', bot: 'DemoBot', destination: target, chat_id: null, expires_at: 4_000_000_000 };

function response(value?: unknown): Response {
  return { ok: true, status: value ? 200 : 204, json: async () => value } as Response;
}

function setup(state: Partial<Connections>, respond: (path: string, body: any, current: Connections) => unknown) {
  const current: Connections = {
    inbound: false, listening: false, pair: null, paired: false, messaging_allowed: true,
    digests: [], routines: [], events: [], error: null, port: null, ...state,
  };
  const calls: [string, any][] = [];
  global.fetch = jest.fn(async (path, options) => {
    if (path === root) return response({ ...current });
    const suffix = String(path).slice(root.length);
    const body = options?.body && JSON.parse(String(options.body));
    calls.push([suffix, body]);
    return response(respond(suffix, body, current));
  });
  render(<ConnectionsPanel />);
  return calls;
}

async function click(name: string) {
  const button = await screen.findByRole('button', { name });
  await waitFor(() => expect(button).toBeEnabled());
  fireEvent.click(button);
}

afterEach(() => { global.fetch = original; });

test('requires an explicit local confirmation for a private destination', async () => {
  const calls = setup({}, (path, body, state) => {
    if (path === '/pair') {
      state.pair = { ...pair, destination: null };
      return { id: 'pair', command: '/pair test-code' };
    }
    if (path === '/pair/check') state.pair = pair;
    if (path === '/pair/confirm') state.paired = true;
    if (path === '/inbound/start') state.inbound = true;
    if (path === '/disconnect') {
      state.pair = null;
      state.paired = false;
      state.inbound = false;
    }
    return undefined;
  });
  const token = await screen.findByLabelText('Bot token');
  expect(token).toHaveAttribute('type', 'password');
  expect(calls).toHaveLength(0);
  fireEvent.change(token, { target: { value: 'fixture' } });
  await click('Begin pairing');
  expect(await screen.findByText('/pair test-code')).toBeVisible();
  await click('Check for my message');
  expect(await screen.findByText('@recipient · Private chat 77 · Topic 9')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Enable private replies' })).toBeNull();
  await click('Confirm private chat');
  expect(calls[2]).toEqual(['/pair/confirm', { id: pair.id, recipient: '77', thread: 9 }]);
  await click('Enable private replies');
  expect(await screen.findByRole('button', { name: 'Stop private replies' })).toBeVisible();
  await click('Disconnect');
  expect(await screen.findByLabelText('Bot token')).toHaveValue('');
});

test('reviews exact attachment and sends proof without an editable recipient or text', async () => {
  const calls = setup({
    pair, paired: true, digests: [{ reference: 'result', run_id: 4, name: 'Review', status: null }],
  }, (path, body, state) => {
    if (path === '/digest/preview') {
      return { ...body, destination: target, proof: 'proof', text: 'Exact digest', expiry: 42 };
    }
    if (path === '/digest/send') state.digests[0].status = 'sent';
    return undefined;
  });
  fireEvent.change(await screen.findByLabelText('Completed result'), { target: { value: 'result' } });
  fireEvent.click(screen.getByLabelText('Attach as digest.txt'));
  await click('Preview digest');
  expect(await screen.findByText('Exact digest')).toBeVisible();
  expect(calls).toHaveLength(1);
  await click('Approve and send');
  expect(calls[1]).toEqual(['/digest/send', {
    id: 'pair', reference: 'result', attachment: true, proof: 'proof', expiry: 42,
  }]);
  expect(await screen.findByText('Telegram confirmed delivery.')).toBeVisible();
  expect(screen.queryByText('Exact digest')).toBeNull();
});

test('shows a signing key once and starts a listener only on request', async () => {
  const calls = setup({
    messaging_allowed: false,
    routines: [{
      id: 8, name: 'Review', prompt: 'Approved prompt', binding: 'snapshot',
      tools: [], access: 'read_only', recipients: [], max_tools: 0, max_turns: 1,
    }],
  }, (path, body, state) => {
    if (path === '/events') {
      state.events = [{ ...body, id: 'source', name: 'Review', active: true }];
      return { id: 'source', secret: 'temporary-key' };
    }
    if (path === '/events/start') {
      state.port = 3301;
      state.listening = true;
    }
    if (path === '/events/revoke') {
      state.events = [];
      state.port = null;
      state.listening = false;
    }
    return undefined;
  });
  fireEvent.change(await screen.findByLabelText('Sender'), { target: { value: 'fixture' } });
  expect(screen.queryByLabelText('Bot token')).toBeNull();
  fireEvent.change(screen.getByLabelText('Event type'), { target: { value: 'ready' } });
  fireEvent.change(screen.getByLabelText('Approved routine'), { target: { value: 'snapshot' } });
  expect(screen.getByText('Approved prompt')).toBeVisible();
  await click('Authorize event source');
  expect(await screen.findByText('temporary-key')).toBeVisible();
  expect(calls).toEqual([['/events', { sender: 'fixture', type: 'ready', routine_id: 8, binding: 'snapshot' }]]);
  await click('Hide signing key');
  expect(screen.queryByText('temporary-key')).toBeNull();
  await click('Start local listener');
  expect(await screen.findByText('http://127.0.0.1:3301/events/source')).toBeVisible();
  await click('Revoke source');
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop listener' })).toBeNull());
});
