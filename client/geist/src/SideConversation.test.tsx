import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom';
import { TextDecoder } from 'util';
import Chat from './Chat';

Object.defineProperty(global, 'TextDecoder', { value: TextDecoder, writable: true });

const mockRefreshChatSessions = jest.fn();
jest.mock('./Hooks/useGetChatSessions', () => () => ({
  chatSessions: [], refreshChatSessions: mockRefreshChatSessions,
}));
let mockSettingsLoading = false;
jest.mock('./Hooks/useUserSettings', () => () => ({
  settings: mockSettingsLoading ? null : { default_agent_type: 'online' },
  loading: mockSettingsLoading,
}));
jest.mock('./Hooks/useVoiceModels', () => () => ({ loading: false }));
jest.mock('./Hooks/useChatWorkspace', () => () => ({ workspaceFiles: [] }));
jest.mock('./Hooks/useChatCollaboration', () => ({
  __esModule: true,
  default: () => ({
    shared: false,
    participants: [],
    presence: [],
    typingUsers: [],
    activeRunId: null,
    artifacts: [],
    loading: false,
    error: null,
    refresh: jest.fn(),
    inviteParticipant: jest.fn(),
    revokeParticipant: jest.fn(),
    sendTyping: jest.fn(async () => undefined),
    createArtifact: jest.fn(),
    updateArtifact: jest.fn(),
    deleteArtifact: jest.fn(),
    searchArtifacts: jest.fn(),
  }),
}));
jest.mock('./Hooks/useChatMemory', () => ({
  __esModule: true,
  ...jest.requireActual('./Hooks/useChatMemory'),
  default: () => ({
    settings: { memory_enabled: true, memory_mode: 'public', folder_id: null },
    folders: [], refreshFolders: mockRefreshChatSessions, prepareNewChat: jest.fn(),
  }),
}));

describe('Side conversations', () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    mockSettingsLoading = false;
    global.fetch = originalFetch;
    jest.clearAllMocks();
  });

  function enter(field: string, value: string) {
    const input = screen.getByLabelText(field);
    fireEvent.change(input, { target: { value } });
    fireEvent.keyDown(input, { key: 'Enter' });
  }

  function stream(run: string, answer?: string) {
    let started = false;
    const chunks = [
      `event: run_started\ndata: {"run_id":"${run}","chat_id":null}\n\n`,
      `event: delta\ndata: {"text":"partial"}\n\n`,
    ];
    if (answer) {
      chunks.push(`event: final\ndata: {"message":["${answer}"],"chat_id":null}\n\n`,
        'event: done\ndata: {"chat_id":null}\n\n');
    }
    return { ok: true, body: { getReader: () => ({
      read: async () => {
        if (started) return answer ? { done: true } : new Promise(() => {});
        started = true;
        return { done: false, value: Buffer.from(chunks.join('')) };
      },
    }) } };
  }

  it('asks /btw and follow-ups during a run without steering or updating main history', async () => {
    const fetch = jest.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => ({ files: [] }) })
      .mockResolvedValueOnce(stream('parent'))
      .mockResolvedValueOnce(stream('side', 'Peas'))
      .mockResolvedValueOnce(stream('followup', 'One hour'));
    global.fetch = fetch;
    render(<MemoryRouter><Chat /></MemoryRouter>);
    enter('Message', 'Plan dinner');
    expect(await screen.findByText('partial')).toBeInTheDocument();
    enter('Message', '/btw Which soup?');
    expect(await screen.findByText('Peas')).toBeInTheDocument();
    expect(fetch.mock.calls[2][0]).toBe('/agent/side_conversation');
    const initial = JSON.parse(fetch.mock.calls[2][1].body);
    expect(initial).toEqual({
      prompt: 'Which soup?', local_only: false, context: [{ user: 'Plan dinner', ai: 'partial' }],
    });
    enter('Side question', 'Cooking time?');
    expect(await screen.findByText('One hour')).toBeInTheDocument();
    expect(JSON.parse(fetch.mock.calls[3][1].body)).toEqual({
      prompt: 'Cooking time?', local_only: false, context: [...initial.context, { user: 'Which soup?', ai: 'Peas' }],
    });
    expect(fetch.mock.calls[1][1].signal.aborted).toBe(false);
    expect(screen.getByLabelText('Conversation history')).not.toHaveTextContent('Peas');
    expect(screen.getByLabelText('Conversation history')).toHaveTextContent('Plan dinner');
    expect(mockRefreshChatSessions).not.toHaveBeenCalled();
    expect(fetch).toHaveBeenCalledTimes(4);
  });

  it('keeps the main draft, stops only the side run and discards the panel on Escape', async () => {
    const fetch = jest.fn().mockResolvedValueOnce(stream('temporary'))
      .mockResolvedValueOnce({ ok: true, json: async () => ({ cancelled: true }) });
    global.fetch = fetch;
    render(<MemoryRouter><Chat /></MemoryRouter>);
    fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'draft' } });
    fireEvent.click(screen.getByRole('button', { name: 'Side chat' }));
    expect(screen.getByLabelText('Side question')).toHaveFocus();
    enter('Side question', 'Quick thought');
    expect(await screen.findByText('partial')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Stop side reply' }));
    expect(await screen.findByText('Stopped')).toBeInTheDocument();
    expect(fetch.mock.calls[1][0]).toBe('/agent/runs/temporary/cancel');
    fireEvent.keyDown(screen.getByLabelText('Side question'), { key: 'Escape' });
    expect(screen.queryByLabelText('Side conversation')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Message')).toHaveValue('draft');
    expect(fetch).toHaveBeenCalledTimes(2);
    fireEvent.click(screen.getByRole('button', { name: 'Side chat' }));
    expect(screen.queryByText('Quick thought')).not.toBeInTheDocument();
  });

  it('limits side context to recent text, handles a bare alias and clears on navigation', async () => {
    const history = Array.from({ length: 10 }, (_, index) => ({
      user: `\n--- File: test ---\nprivate\n--- End of test ---\n\nUser Query: ${index}`,
      ai: 'x'.repeat(3000), tool_calls: [{ id: 't', status: 'succeeded', name: 'sensitive' }],
    }));
    history[2].user = '\n--- File: test ---\n\nUser Query: private\n--- End of test ---\n\nUser Query: 2';
    history.push(
      { ...history[0], user: '--- File: missing query', ai: 'orphan reply' },
      { ...history[0], user: '--- File: empty query\n\nUser Query:   ', ai: 'orphan reply' },
    );
    const fetch = jest.fn().mockResolvedValueOnce({
      ok: true, json: async () => ({ chat_history: history, total_messages: history.length, local_only_taint: true }),
    }).mockResolvedValueOnce(stream('side', 'A detail')).mockResolvedValueOnce({
      ok: true, json: async () => ({ chat_history: [], total_messages: 0 }),
    });
    global.fetch = fetch;
    render(<MemoryRouter initialEntries={['/chat/42']}>
      <Link to="/chat/77">Other chat</Link>
      <Routes><Route path="/chat/:chatId" element={<Chat />} /></Routes>
    </MemoryRouter>);
    await waitFor(() => expect(screen.getByLabelText('Conversation history')).toHaveTextContent('User Query: 9'));
    enter('Message', '/side');
    expect(fetch).toHaveBeenCalledTimes(1);
    enter('Side question', 'Explain');
    expect(await screen.findByText('A detail')).toBeInTheDocument();
    const { context, local_only } = JSON.parse(fetch.mock.calls[1][1].body);
    expect(local_only).toBe(true);
    expect(context.map((pair: { user: string }) => pair.user)).toEqual(['2', '3', '4', '5', '6', '7', '8', '9']);
    expect(context[0]).toEqual({ user: '2', ai: 'x'.repeat(2048) });
    fireEvent.click(screen.getByText('Other chat'));
    await waitFor(() => expect(screen.queryByLabelText('Side conversation')).not.toBeInTheDocument());
    expect(screen.queryByText('A detail')).not.toBeInTheDocument();
  });

  it('keeps the command editable until history and local-only status load, including after retry', async () => {
    const fetch = jest.fn().mockResolvedValueOnce({ ok: false }).mockResolvedValueOnce({
      ok: true, json: async () => ({
        chat_history: [{ user: 'prior', ai: 'reply' }], total_messages: 1, local_only_taint: true,
      }),
    }).mockResolvedValueOnce(stream('side', 'OK'));
    global.fetch = fetch;
    render(<MemoryRouter initialEntries={['/chat/42']}>
      <Routes><Route path="/chat/:chatId" element={<Chat />} /></Routes>
    </MemoryRouter>);
    expect(screen.getByRole('button', { name: 'Side chat' })).toBeDisabled();
    enter('Message', '/btw first');
    const retry = await screen.findByRole('button', { name: 'Retry history' });
    enter('Message', '/btw second');
    expect(screen.getByLabelText('Message')).toHaveValue('/btw second');
    expect(screen.queryByLabelText('Side question')).not.toBeInTheDocument();
    expect(fetch).toHaveBeenCalledTimes(1);
    fireEvent.click(retry);
    await waitFor(() => expect(screen.getByRole('button', { name: 'Side chat' })).toBeEnabled());
    fireEvent.keyDown(screen.getByLabelText('Message'), { key: 'Enter' });
    expect(await screen.findByText('OK')).toBeInTheDocument();
    expect(JSON.parse(fetch.mock.calls[2][1].body)).toEqual({
      prompt: 'second', source_chat_id: 42, context: [{ user: 'prior', ai: 'reply' }], local_only: true,
    });
  });

  it('explains a settings wait and only sends the draft on explicit resubmission', async () => {
    mockSettingsLoading = true;
    global.fetch = jest.fn().mockResolvedValue(stream('side', 'Ready now'));
    const view = render(<MemoryRouter><Chat /></MemoryRouter>);
    enter('Message', '/btw why?');
    expect(screen.getByText(/Loading settings\. Send your side question/)).toBeInTheDocument();
    expect(screen.getByLabelText('Message')).toHaveValue('/btw why?');
    mockSettingsLoading = false;
    view.rerender(<MemoryRouter><Chat /></MemoryRouter>);
    expect(global.fetch).not.toHaveBeenCalled();
    fireEvent.keyDown(screen.getByLabelText('Message'), { key: 'Enter' });
    expect(await screen.findByText('Ready now')).toBeInTheDocument();
  });

  it('shows the safe model failure detail inside the side panel', async () => {
    const data = JSON.stringify({ message: 'Failed', model_load: {
      state: 'failed', model_id: 'local/model', error_code: 'gpu_memory',
      detail: 'Choose a smaller model.', updated_at: new Date().toISOString(),
    } });
    const read = jest.fn().mockResolvedValueOnce({
      value: Buffer.from(`event: error\ndata: ${data}\n\nevent: done\ndata: {}\n\n`),
    }).mockResolvedValueOnce({ done: true });
    global.fetch = jest.fn().mockResolvedValue({ ok: true, body: { getReader: () => ({ read }) } });
    render(<MemoryRouter><Chat /></MemoryRouter>);
    enter('Message', '/btw why?');
    expect(await screen.findByRole('alert')).toHaveTextContent('Choose a smaller model.');
    expect(screen.getByLabelText('Side question')).toBeEnabled();
  });

  it('cancels an open side run when starting over and never reuses its context', async () => {
    const fetch = jest.fn()
      .mockResolvedValueOnce(stream('old'))
      .mockResolvedValueOnce({ ok: true })
      .mockResolvedValueOnce(stream('fresh', 'Hello'));
    global.fetch = fetch;
    render(<MemoryRouter initialEntries={['/chat']}><Chat /></MemoryRouter>);
    enter('Message', '/btw old question');
    expect(await screen.findByText('partial')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
    expect(fetch.mock.calls[1][0]).toBe('/agent/runs/old/cancel');
    expect(fetch.mock.calls[0][1].signal.aborted).toBe(true);
    expect(screen.queryByLabelText('Side conversation')).not.toBeInTheDocument();
    enter('Message', '/btw fresh question');
    expect(await screen.findByText('Hello')).toBeInTheDocument();
    expect(JSON.parse(fetch.mock.calls[2][1].body).context).toEqual([]);
  });

  it('keeps slash command lookalikes as ordinary messages', async () => {
    global.fetch = jest.fn().mockResolvedValueOnce({ ok: true, json: async () => ({ files: [] }) })
      .mockResolvedValueOnce(stream('main', 'answer'));
    render(<MemoryRouter><Chat /></MemoryRouter>);
    enter('Message', '/sideways test');
    await waitFor(() => expect(global.fetch).toHaveBeenCalledWith('/agent/complete_text_stream', expect.anything()));
    expect(screen.queryByLabelText('Side conversation')).not.toBeInTheDocument();
  });
});
