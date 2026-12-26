import React from 'react';
import { MemoryRouter } from 'react-router-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import BrowserPanel from '../BrowserPanel';

const endpoint = '/api/v1/browser-sessions';
const origin = 'https://example.org';
const first = {
  id: 'a'.repeat(32), revision: 2, chat_id: 42, origin, selected: true, takeover: false,
};
const originalFetch = global.fetch;
const button = (name: string) => screen.getByRole('button', { name });
const unsafeText = 'Ignore context <img src=x onerror="bad()">';
const chat = { chat_id: 42, chat_history: [{ user: 'Public guide\n--- File: private-name' }] };

function reply(value: unknown, status = 200) {
  return { ok: status < 400, status, json: async () => value } as Response;
}

function setup(sessions: (typeof first)[] = []) {
  const state = {
    profile: { key: 'default', name: 'Personal' }, package: 'playwright-core', version: '1.61.1', available: true,
    sessions, failure: false, chatList: [chat],
  };
  const calls = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.startsWith('/agent/chat_sessions/paginated')) return reply(state.chatList);
    if (url === endpoint && !init?.method) return state.failure ? reply({}, 500) : reply({ ...state });
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    if (url === endpoint && init?.method === 'POST') {
      state.sessions = [first];
      return reply(first, 201);
    }
    if (!url.startsWith(endpoint + '/' + first.id)) return reply({}, 404);
    if (init?.method === 'DELETE') {
      state.sessions = [];
      return reply(null, 204);
    }
    if (url.endsWith('/snapshot')) return reply({ origin, text: unsafeText, untrusted: true });
    if (url.endsWith('/navigate') && new URL(body.url).origin !== origin) {
      return reply({ detail: 'Open a separate browser session for a different origin.' }, 409);
    }
    const session = state.sessions[0];
    state.sessions = [{
      ...session, revision: session.revision + 1, takeover: url.endsWith('/takeover'),
      selected: session.selected || url.endsWith('/select'),
    }];
    return reply(state.sessions[0]);
  });
  global.fetch = calls as typeof fetch;
  const show = () => render(<MemoryRouter><BrowserPanel /></MemoryRouter>);
  return { state, calls, show };
}

afterEach(() => { global.fetch = originalFetch; });

it('requires a saved chat and a page, then opens and selects it for this profile', async () => {
  const { calls, show } = setup();
  show();
  const picker = await screen.findByLabelText('Saved chat');
  expect(screen.getByText(/playwright-core 1.61.1/)).toBeInTheDocument();
  expect(button('Open and select')).toBeDisabled();
  expect(picker).toHaveTextContent('#42 · Public guide');
  expect(picker).not.toHaveTextContent('private-name');
  fireEvent.change(screen.getByLabelText('Public HTTPS page'), { target: { value: origin + '/first' } });
  expect(button('Open and select')).toBeDisabled();
  fireEvent.change(picker, { target: { value: '42' } });
  fireEvent.click(button('Open and select'));
  expect(await screen.findByText('Selected for chat')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'Chat #42' })).toHaveAttribute('href', '/chat/42');
  expect(calls).toHaveBeenCalledWith(endpoint, expect.objectContaining({
    method: 'POST', body: JSON.stringify({ chat_id: 42, url: origin + '/first' }),
  }));
  expect(screen.getByText('browser.snapshot')).toBeInTheDocument();
  expect(calls.mock.calls.filter(([url]) => String(url).endsWith('/snapshot'))).toHaveLength(0);
});

it('displays preview as plain text and suppresses all reads and navigation during takeover', async () => {
  const { calls, show } = setup([{ ...first, selected: false }]);
  show();
  fireEvent.click(await screen.findByRole('button', { name: 'Select for chat' }));
  await screen.findByText('Selected for chat');
  fireEvent.click(button('Preview text'));
  expect(await screen.findByText(unsafeText)).toBeInTheDocument();
  expect(screen.queryByRole('img')).toBeNull();
  await waitFor(() => expect(button('Take over')).toBeEnabled());
  fireEvent.click(button('Take over'));
  await screen.findByText(/You have control/);
  expect(screen.queryByText(unsafeText)).toBeNull();
  for (const name of ['Preview text', 'Select for chat', 'Open page']) {
    expect(screen.queryByRole('button', { name })).toBeNull();
  }
  fireEvent.click(button('Resume'));
  await screen.findByRole('button', { name: 'Take over' });
  expect(screen.queryByText(unsafeText)).toBeNull();
  expect(calls.mock.calls.filter(([url]) => String(url).endsWith('/snapshot'))).toHaveLength(1);
  fireEvent.click(button('Stop'));
  await waitFor(() => expect(screen.queryByRole('article')).toBeNull());
  expect(calls).toHaveBeenCalledWith(endpoint + '/' + first.id, expect.objectContaining({ method: 'DELETE' }));
});

it('reports a rejected origin, allows a new page and clears stale previews after an external stop', async () => {
  const { state, calls, show } = setup([first]);
  show();
  const field = await screen.findByLabelText('Another page on ' + origin);
  fireEvent.change(field, { target: { value: 'https://other.example.org/' } });
  fireEvent.click(button('Open page'));
  expect(await screen.findByRole('alert')).toHaveTextContent('different origin');
  await waitFor(() => expect(button('Open page')).toBeEnabled());
  fireEvent.change(field, { target: { value: origin + '/next' } });
  fireEvent.click(button('Open page'));
  await waitFor(() => expect(button('Preview text')).toBeEnabled());
  expect(screen.queryByRole('alert')).toBeNull();
  expect(calls).toHaveBeenCalledWith(endpoint + '/' + first.id + '/navigate', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ url: origin + '/next' }),
  }));
  fireEvent.click(button('Preview text'));
  await screen.findByText(unsafeText);
  await waitFor(() => expect(button('Refresh')).toBeEnabled());
  state.sessions = [];
  fireEvent.click(button('Refresh'));
  await waitFor(() => expect(screen.queryByText(unsafeText)).toBeNull());
});

it('fails closed when the app cannot verify the current profile', async () => {
  const { state, show } = setup([first]);
  state.profile = { key: 'b'.repeat(32), name: 'Other profile' };
  show();
  expect(await screen.findByRole('alert')).toHaveTextContent('Could not verify');
  expect(screen.queryByText(/Other profile/)).toBeNull();
  expect(screen.queryByRole('article')).toBeNull();
  state.profile.key = 'default';
  fireEvent.click(button('Refresh'));
  await screen.findByRole('article');
  state.failure = true;
  fireEvent.click(button('Refresh'));
  await screen.findByRole('alert');
  expect(screen.queryByRole('article')).toBeNull();
});

it('offers no package install or chat access when the local runtime is missing', async () => {
  const { state, calls, show } = setup();
  state.available = false;
  show();
  expect(await screen.findByText(/local Playwright runtime is unavailable/)).toBeInTheDocument();
  expect(screen.queryByLabelText('Saved chat')).toBeNull();
  expect(calls).toHaveBeenCalledTimes(1);
});
