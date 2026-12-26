import React from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom';
import Chat from './Chat';
import { installResizeObserverMock } from './testUtils/mockResizeObserver';

const mockPrepareNewChat = jest.fn();
const mockCompleteText = jest.fn();
let mockMemoryEnabled = true;
let mockAssignedId: number | null = null;
const mockSetScope = jest.fn(async () => true);
const mockSetChatFolder = jest.fn(async () => true);
const mockRefreshChatSessions = jest.fn();
const mockRefreshFolders = jest.fn();
const mockRetryLocalRuntime = jest.fn();
const mockDownloadLocalArtifact = jest.fn();
const mockRefreshLocalArtifacts = jest.fn();
let mockUserSettings: any = null;
let mockLocalRuntimeStatus: any = null;
let mockLocalArtifact: any = null;
let mockLocalArtifactsError: string | null = null;
let mockCompletedTurn: {
  run_id: string;
  prompt: string;
  message: string;
  origin_chat_id: number | null;
  chat_id: number;
} | null = null;
let mockActiveTurn: any = null;
let mockUseRealTranscript = false;

jest.mock('./Hooks/useGetChatSessions', () => ({
  __esModule: true,
  default: () => ({
    chatSessions: [
      {
        chat_id: 42,
        create_date: '2026-07-09T10:00:00.000Z',
        chat_history: [{ user: 'Plan Geist drawer behavior', ai: 'Done' }],
        folder_id: null,
        memory_enabled: true,
        memory_mode: 'public',
      }
    ],
    loading: false,
    error: null,
    hasMore: false,
    loadMore: jest.fn(),
    refreshChatSessions: mockRefreshChatSessions,
  })
}));

jest.mock('./Hooks/useCompleteText', () => ({
  __esModule: true,
  getAgentTypeFromSettings: jest.requireActual('./Hooks/useCompleteText').getAgentTypeFromSettings,
  default: () => ({
    prompt: null,
    completeText: mockCompleteText,
    cancelGeneration: jest.fn(),
    resetChatSession: jest.fn(),
    loading: false,
    error: null,
    completedText: null,
    completedTurn: mockCompletedTurn,
    activeTurn: mockActiveTurn,
    state_chat_id: mockAssignedId
  })
}));

jest.mock('./Hooks/useFileContext', () => ({
  __esModule: true,
  default: () => ({
    processMessage: jest.fn(async (message: string) => ({
      originalMessage: message,
      enhancedMessage: message,
      references: [],
      contexts: [],
      hasUnresolvedReferences: false
    })),
    isProcessing: false,
    error: null,
    clearCache: jest.fn()
  })
}));

jest.mock('./Hooks/useUserSettings', () => ({
  __esModule: true,
  default: () => ({ settings: mockUserSettings })
}));

jest.mock('./Hooks/useChatWorkspace', () => ({
  __esModule: true,
  default: () => ({
    workspaceRoot: null,
    workspaceFiles: [],
    changeWorkspaceRoot: jest.fn(),
    searchWorkspaceFiles: jest.fn(),
    refreshWorkspaceFiles: jest.fn(),
  })
}));

jest.mock('./Hooks/useLocalRuntimeReadiness', () => ({
  __esModule: true,
  default: () => ({
    status: mockLocalRuntimeStatus,
    retry: mockRetryLocalRuntime,
  })
}));

jest.mock('./Hooks/useLocalArtifacts', () => ({
  __esModule: true,
  default: () => ({
    artifacts: mockLocalArtifact ? [mockLocalArtifact] : [],
    loaded: true,
    error: mockLocalArtifactsError,
    refreshLocalArtifacts: mockRefreshLocalArtifacts,
    downloadArtifact: mockDownloadLocalArtifact,
  }),
  isArtifactInstalling: (artifact: { status?: string } | undefined) => Boolean(
    artifact && ['queued', 'downloading', 'cancelling'].includes(artifact.status ?? ''),
  ),
}));

jest.mock('./Hooks/useChatMemory', () => ({
  __esModule: true,
  getMemoryScope: (settings: {
    memory_enabled: boolean;
    memory_mode: 'public' | 'private';
    folder_id: number | null;
  }) => {
    if (!settings.memory_enabled) return { kind: 'disabled' };
    if (settings.folder_id !== null) {
      return { kind: 'folder', folderId: settings.folder_id };
    }
    return { kind: settings.memory_mode };
  },
  default: () => ({
    settings: {
      memory_enabled: mockMemoryEnabled,
      memory_mode: 'public',
      folder_id: null,
      effective_scope: 'public',
      status: 'ready',
    },
    folders: [
      {
        folder_id: 9,
        name: 'Research',
        color: 'violet',
        chat_count: 0,
      },
    ],
    loading: false,
    error: null,
    refreshFolders: mockRefreshFolders,
    createFolder: jest.fn(),
    renameFolder: jest.fn(),
    deleteFolder: jest.fn(),
    setScope: mockSetScope,
    prepareNewChat: mockPrepareNewChat,
    setChatFolder: mockSetChatFolder,
  }),
}));

jest.mock('./Components/ChatTextArea', () => {
  const React = require('react');
  return {
    __esModule: true,
    default: React.forwardRef((props: { chatHistory: unknown[] }, ref: React.Ref<HTMLDivElement>) => {
      if (mockUseRealTranscript) {
        const Transcript = jest.requireActual('./Components/ChatTextArea').default;
        return <Transcript {...props} ref={ref} />;
      }
      const { chatHistory } = props;
      return <div ref={ref}>
        <span data-message-count={chatHistory.length}>Chat transcript</span>
        {chatHistory.map((_, index) => <div key={index} className="chat-turn" data-index={index}><div data-testid={`assistant-turn-${index}`} className="chat-message-ai" /></div>)}
      </div>;
    })
  };
});

jest.mock('./Components/EnhancedChatInput', () => ({
  __esModule: true,
  default: ({ value, onChange, disabled, placeholder, agentType, modelLoading, onShowModelError, handleKeyDown }: {
    value: string;
    onChange: (value: string) => void;
    disabled?: boolean;
    placeholder?: string;
    agentType?: string;
    modelLoading?: boolean;
    onShowModelError?: () => void;
    handleKeyDown?: React.KeyboardEventHandler<HTMLTextAreaElement>;
  }) => (
    <>
    <textarea
      aria-label="Message"
      data-agent-type={agentType}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      onKeyDown={handleKeyDown}
      disabled={disabled}
      placeholder={modelLoading ? '' : placeholder}
    />
    {modelLoading && <div role="status">Loading model…</div>}
    {onShowModelError && <button onClick={onShowModelError}>See more…</button>}
    </>
  )
}));

jest.mock('./Components/MemoryExplorer', () => ({
  __esModule: true,
  default: () => <div>Memory explorer</div>,
}));

describe('Chat history panel', () => {
  beforeEach(() => {
    window.localStorage.clear();
    jest.clearAllMocks();
    mockCompletedTurn = null;
    mockMemoryEnabled = true;
    mockAssignedId = null;
    mockCompleteText.mockReset();
    mockActiveTurn = null;
    mockUserSettings = null;
    mockLocalRuntimeStatus = null;
    mockLocalArtifact = null;
    mockLocalArtifactsError = null;
  });

  const originalFetch = global.fetch;
  const originalScroll = HTMLElement.prototype.scrollIntoView;
  afterEach(() => {
    mockUseRealTranscript = false;
    jest.restoreAllMocks();
    global.fetch = originalFetch;
    HTMLElement.prototype.scrollIntoView = originalScroll;
  });

  function openChat(path = '/chat') {
    mockUseRealTranscript = true;
    return render(<MemoryRouter initialEntries={[path]}>
      <Link to="/chat/99">Other chat</Link>
      <Routes>
        <Route path="/chat" element={<Chat />} />
        <Route path="/chat/:chatId" element={<Chat />} />
      </Routes>
    </MemoryRouter>);
  }

  function send(message: string) {
    const input = screen.getByRole('textbox', { name: 'Message' });
    fireEvent.change(input, { target: { value: message } });
    fireEvent.keyDown(input, { key: 'Enter' });
  }

  function pasteScreenshot() {
    jest.spyOn(window, 'Image').mockImplementation(() => {
      const image = document.createElement('img');
      void Promise.resolve().then(() => image.dispatchEvent(new Event('load')));
      return image;
    });
    fireEvent.paste(screen.getByRole('textbox', { name: 'Message' }), {
      clipboardData: { files: [new File(['abc'], 'example.png', { type: 'image/png' })] },
    });
  }

  const response = (body: unknown, ok = true) => ({ ok, json: async () => body } as Response);

  it('edits a saved question in a separate chat without sending the draft or leaking it on navigation', async () => {
    global.fetch = jest.fn(async (url: RequestInfo | URL) => {
      if (String(url).endsWith('/branch')) return response({ chat_id: 61, draft: 'Editable question' });
      if (String(url).includes('/api/v1/sessions/')) {
        return response({ items: [], branch: null, interrupted: null, context: { excluded: [] } });
      }
      return response({ chat_history: [{ user: 'Editable question', ai: 'Original answer', turn_id: 'turn' }], total_messages: 1 });
    });
    openChat('/chat/42');
    fireEvent.click(await screen.findByRole('button', { name: 'Session' }));
    await screen.findByText('Background prompt');
    fireEvent.click(screen.getByText('Branch'));
    fireEvent.click(screen.getByText('Edit prompt in new branch'));
    await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(expect.stringContaining('/chat_history/61/')));
    expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue('Editable question');
    expect(mockCompleteText).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText('Other chat'));
    await waitFor(() => expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue(''));
  });
  const emptyHistory = { total_messages: 0, chat_history: [] };

  it('reviews selected requests, then pins the approved revision to a fresh chat exactly once', async () => {
    const source = { chat_id: 42, turn_ids: ['correct'], source_ids: ['f'.repeat(64)] };
    const approved = { name: 'Write notes', instructions: 'Summarize in one paragraph.' };
    const skill = {
      skill_id: 'a'.repeat(32), name: approved.name, current_revision: 1, enabled: true, origin: 'chat',
      revisions: [{ instructions: approved.instructions, revision: 1, has_source: true, origin: 'chat' }],
    };
    const request = jest.fn(async (url: RequestInfo | URL, options?: RequestInit) => {
      if (String(url).includes('/chat_history/')) return response({ total_messages: 2, chat_history: [
        { turn_id: 'skip', user: 'Unselected text', ai: 'Skip this' },
        { turn_id: 'correct', user: 'Actually use a single paragraph', ai: 'Fixed' },
      ] });
      if (String(url).endsWith('/draft')) return response({ instructions: 'A single paragraph', source, omitted: 0 });
      if (String(url).endsWith('/preflight')) return { ok: true, status: 204 } as Response;
      return response(options?.method === 'POST' ? skill : []);
    });
    global.fetch = request;
    openChat('/chat/42');
    await screen.findByText('Fixed');
    fireEvent.click(screen.getByRole('button', { name: 'Skills' }));
    await screen.findByText('No saved skills yet.');
    fireEvent.click(screen.getByRole('button', { name: 'Draft from chat' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Actually use a single paragraph' }));
    fireEvent.click(screen.getByRole('button', { name: /Draft from selected turns/ }));
    expect(await screen.findByLabelText('Instructions')).toHaveValue('A single paragraph');
    expect(request).toHaveBeenCalledWith('/api/v1/skills/draft', expect.objectContaining({
      body: JSON.stringify({ chat_id: 42, turn_ids: ['correct'] }),
    }));
    fireEvent.change(screen.getByLabelText('Skill name'), { target: { value: approved.name } });
    fireEvent.change(screen.getByLabelText('Instructions'), { target: { value: approved.instructions } });
    fireEvent.click(screen.getByText('Compare with original'));
    expect(screen.getByText('A single paragraph')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Approve and save' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Test in a new chat' }));
    expect(request).toHaveBeenCalledWith('/api/v1/skills/', expect.objectContaining({
      method: 'POST', body: JSON.stringify({ ...approved, approved: true, source }),
    }));
    await waitFor(() => expect(mockPrepareNewChat).toHaveBeenCalledWith({ kind: 'disabled' }));
    expect(screen.queryByText('Unselected text')).not.toBeInTheDocument();
    expect(await screen.findByRole('group', { name: 'Selected skills' })).toHaveTextContent('Write notes · v1');
    expect(mockCompleteText).not.toHaveBeenCalled();
    send('Quarterly project');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledWith('Quarterly project', null, expect.anything(), {
      skills: [{ skill_id: skill.skill_id, revision: 1 }],
      onRejected: expect.any(Function),
    }));
    expect(screen.queryByRole('group', { name: 'Selected skills' })).not.toBeInTheDocument();
    send('Another task');
    await waitFor(() => expect(mockCompleteText).toHaveBeenLastCalledWith('Another task', null, expect.anything()));
  });

  it('keeps the current chat and its unsent text until a fresh test is checked and confirmed', async () => {
    const skill = {
      skill_id: 'b'.repeat(32), name: 'Review notes', current_revision: 2, enabled: true, origin: 'manual',
      revisions: [{ instructions: 'Look for omissions.', revision: 2, has_source: false, origin: 'edit' }],
    };
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
    let approved = false;
    global.fetch = jest.fn(async (url: RequestInfo | URL) => {
      if (String(url).endsWith('/preflight')) {
        return approved ? { ok: true, status: 204 } as Response : response({ detail: 'Skill unavailable.' }, false);
      }
      if (String(url).endsWith('/skills/')) return response([skill]);
      if (String(url).endsWith(skill.skill_id)) return response(skill);
      return response(emptyHistory);
    });
    openChat('/chat/42');
    const message = screen.getByRole('textbox', { name: 'Message' });
    fireEvent.change(message, { target: { value: 'My unsent message' } });
    fireEvent.click(screen.getByRole('button', { name: 'Skills' }));
    fireEvent.click(await screen.findByRole('button', { name: /Review notes/ }));
    const test = await screen.findByRole('button', { name: 'Test in a new chat' });
    fireEvent.click(test);
    expect(await screen.findByText('Skill unavailable.')).toBeInTheDocument();
    expect(confirm).not.toHaveBeenCalled();
    expect(mockPrepareNewChat).not.toHaveBeenCalled();
    approved = true;
    fireEvent.click(test);
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1));
    expect(mockPrepareNewChat).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Use for next message' }));
    await screen.findByRole('group', { name: 'Selected skills' });
    expect(message).toHaveValue('My unsent message');
    expect(mockCompleteText).not.toHaveBeenCalled();

    mockCompleteText.mockImplementationOnce(async (_text, _chatId, _memory, options) => options.onRejected());
    send('My unsent message');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledTimes(1));
    expect(mockCompleteText.mock.calls[0][1]).toBe(42);
    expect(message).toHaveValue('My unsent message');
    expect(screen.getByRole('group', { name: 'Selected skills' })).toHaveTextContent('Review notes · v2');

    send('Another private draft');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledTimes(2));
    const rejected = mockCompleteText.mock.calls[1][3].onRejected;
    fireEvent.click(screen.getByText('Other chat'));
    await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(expect.stringContaining('/chat_history/99/')));
    act(() => rejected());
    expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue('');
    expect(screen.queryByRole('group', { name: 'Selected skills' })).not.toBeInTheDocument();
  });

  it('applies capped tool permissions to one text request and drops them on navigation', async () => {
    global.fetch = jest.fn().mockResolvedValue(response(emptyHistory));
    openChat();
    const configure = () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run options' }));
      fireEvent.change(screen.getByLabelText('Tool access'), { target: { value: 'read_only' } });
      fireEvent.change(screen.getByLabelText('Maximum turns'), { target: { value: '3' } });
      fireEvent.change(screen.getByLabelText('Maximum tool calls'), { target: { value: '0' } });
      fireEvent.change(screen.getByLabelText('Time limit (seconds)'), { target: { value: '120' } });
      fireEvent.click(screen.getByRole('button', { name: 'Apply to next turn' }));
    };
    configure();
    expect(screen.getByRole('button', { name: /Read only/ })).toHaveAttribute('aria-pressed', 'true');
    send('Plan a review');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledWith('Plan a review', null, expect.anything(), {
      runOptions: { profile: 'read_only', max_turns: 3, max_tool_calls: 0, timeout_seconds: 120 },
      onRejected: expect.any(Function),
    }));
    configure();
    fireEvent.click(screen.getByText('Other chat'));
    expect(await screen.findByRole('button', { name: 'Run options' })).toHaveAttribute('aria-pressed', 'false');
    act(() => mockCompleteText.mock.calls[0][3].onRejected());
    expect(screen.getByRole('button', { name: 'Run options' })).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue('');
    send('Ordinary request');
    await waitFor(() => expect(mockCompleteText).toHaveBeenLastCalledWith('Ordinary request', 99, expect.anything()));
  });

  it('blocks a text-only model before uploading any bytes and keeps the draft editable', async () => {
    mockUserSettings = { default_agent_type: 'online' };
    const request = jest.fn().mockResolvedValue(response({ detail: 'Select a vision model.' }, false));
    global.fetch = request;
    openChat();
    pasteScreenshot();
    expect(await screen.findByAltText('Screenshot 1')).toHaveAttribute('src', 'data:image/png;base64,YWJj');
    fireEvent.click(screen.getByRole('button', { name: 'Enlarge screenshot 1' }));
    expect(screen.getByRole('dialog', { name: 'Screenshot preview' })).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Close preview' }));
    expect(request).not.toHaveBeenCalled();
    send('Read this');
    expect(await screen.findByText('Select a vision model.')).toBeInTheDocument();
    expect(request.mock.calls[0][0]).toBe('/agent/vision/preflight');
    expect(JSON.parse(request.mock.calls[0][1].body)).toEqual({
      agent_type: 'HTTPAGENT', chat_id: null, image_ids: [], temporary_images: false,
    });
    expect(mockCompleteText).not.toHaveBeenCalled();
    expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue('Read this');
    fireEvent.click(screen.getByRole('button', { name: 'Remove screenshot 1' }));
    send('Text only');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledWith('Text only', null, expect.anything()));
    expect(request).toHaveBeenCalledTimes(1);
  });

  it('asks before sharing a saved screenshot, preserves a declined draft and binds approval to the request', async () => {
    mockUserSettings = { default_agent_type: 'online' };
    const request = jest.fn().mockResolvedValueOnce(response({
      total_messages: 1, chat_history: [{ user: 'Look', ai: 'OK', image_ids: ['pic1'] }],
    })).mockResolvedValue(response({
      consent_required: true, provider: 'OnlineAI', destination: 'api.example.test', model: 'vision',
      image_consent: 'approved-destination',
    }));
    global.fetch = request;
    mockCompleteText.mockImplementation(async (_prompt, _id, _settings, execution) => execution.onFinal({}));
    openChat('/chat/42');
    expect(await screen.findByAltText('Saved screenshot 1')).toHaveAttribute('src', '/agent/chat_sessions/42/images/pic1');
    fireEvent.click(screen.getByRole('button', { name: 'Reuse screenshot 1' }));
    send('Check again');
    const dialog = await screen.findByRole('alertdialog');
    expect(dialog).toHaveTextContent('OnlineAI (api.example.test)');
    expect(mockCompleteText).not.toHaveBeenCalled();
    fireEvent.keyDown(within(dialog).getByText('Keep editing'), { key: 'Escape' });
    expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue('Check again');
    expect(screen.getByAltText('Screenshot 1')).toBeInTheDocument();
    send('Check again');
    fireEvent.click(await screen.findByRole('button', { name: 'Send screenshots' }));
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledTimes(1));
    expect(JSON.parse(request.mock.calls[2][1].body)).toMatchObject({ chat_id: 42, image_ids: ['pic1'] });
    expect(mockCompleteText.mock.calls[0][3].attachments).toEqual({
      images: [], image_ids: ['pic1'], temporary_images: false, image_consent: 'approved-destination',
    });
    expect(screen.queryByAltText('Screenshot 1')).not.toBeInTheDocument();
    expect(screen.getByAltText('Saved screenshot 1')).toBeInTheDocument();
  });

  it('keeps Incognito images only for follow-ups in the current chat', async () => {
    mockUserSettings = { privacy_mode: 'local_only', default_agent_type: 'default' };
    mockMemoryEnabled = false;
    const request = jest.fn(async url => response(String(url).includes('/vision/')
      ? { consent_required: false, image_consent: null }
      : emptyHistory));
    global.fetch = request;
    mockCompleteText.mockImplementation(async (_prompt, _id, _settings, execution) => {
      mockAssignedId = 42;
      execution.onFinal({});
    });
    openChat();
    pasteScreenshot();
    expect(await screen.findByText(/Included in follow-ups/)).toBeInTheDocument();
    expect(screen.getByText(/Saved text may still describe the image/)).toBeInTheDocument();
    send('What is this?');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledTimes(1));
    expect(mockCompleteText.mock.calls[0][3].attachments).toEqual({
      images: ['data:image/png;base64,YWJj'], image_ids: [], image_consent: null, temporary_images: true,
    });
    await waitFor(() => expect(request).toHaveBeenCalledWith('/agent/chat_history/42/paginated?page=1&page_size=20'));
    send('And the color?');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledTimes(2));
    expect(mockCompleteText.mock.calls[1][3].attachments).toEqual(mockCompleteText.mock.calls[0][3].attachments);
    expect(mockCompleteText.mock.calls[1][1]).toEqual(42);
    expect(JSON.stringify(window.localStorage)).not.toContain('base64');
    fireEvent.click(screen.getByText('Other chat'));
    expect(screen.queryByAltText('Screenshot 1')).not.toBeInTheDocument();
    await waitFor(() => expect(request).toHaveBeenCalledTimes(4));
  });

  it('discards pending preflight on navigation, including late approvals', async () => {
    let resolve!: (value: Response) => void;
    const preflight = new Promise<Response>(done => { resolve = done; });
    global.fetch = jest.fn().mockReturnValueOnce(preflight).mockResolvedValue(response(emptyHistory));
    mockUserSettings = { default_agent_type: 'online' };
    openChat();
    pasteScreenshot();
    await screen.findByAltText('Screenshot 1');
    send('Review');
    fireEvent.click(screen.getByText('Other chat'));
    await act(async () => { resolve(response({ consent_required: false, image_consent: 'previous-chat' })); });
    expect(mockCompleteText).not.toHaveBeenCalled();
    expect(screen.queryByAltText('Screenshot 1')).not.toBeInTheDocument();
  });

  it('drops Incognito screenshots before switching back to regular mode', async () => {
    mockUserSettings = { privacy_mode: 'local_only', default_agent_type: 'default' };
    mockMemoryEnabled = false;
    const view = () => <MemoryRouter initialEntries={['/chat']}><Chat /></MemoryRouter>;
    const { rerender } = render(view());
    pasteScreenshot();
    await screen.findByAltText('Screenshot 1');
    mockUserSettings = { privacy_mode: 'standard', default_agent_type: 'online' };
    rerender(view());
    expect(screen.queryByAltText('Screenshot 1')).not.toBeInTheDocument();
    send('Leave it here');
    await waitFor(() => expect(mockCompleteText).toHaveBeenCalledWith('Leave it here', null, expect.anything()));
  });

  it('rejects unsupported and excessive images before reading files', async () => {
    global.fetch = jest.fn();
    openChat();
    const input = screen.getByRole('textbox', { name: 'Message' });
    const file = new File(['abc'], 'image.png', { type: 'image/png' });
    fireEvent.drop(input, { dataTransfer: { files: Array(5).fill(file) } });
    expect(screen.getByRole('alert')).toHaveTextContent('up to four');
    fireEvent.drop(input, { dataTransfer: { files: [new File(['abc'], 'image.svg', { type: 'image/svg+xml' })] } });
    expect(screen.getByRole('alert')).toHaveTextContent('PNG or JPEG');
    Object.defineProperty(file, 'size', { value: 8 * 1024 * 1024 + 1 });
    fireEvent.drop(input, { dataTransfer: { files: [file] } });
    expect(screen.getByRole('alert')).toHaveTextContent('8 MiB each');
    expect(global.fetch).not.toHaveBeenCalled();
  });

  it('requires confirmation to delete a chat and clears its cached title on success', async () => {
    const confirm = jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    window.localStorage.setItem('geist.chatTitles', JSON.stringify({ 42: 'Example' }));
    global.fetch = jest.fn().mockResolvedValue(response(emptyHistory));
    openChat('/chat/42');
    fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
    const trigger = screen.getByRole('button', { name: 'Chat options for Example' });
    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('menuitem', { name: 'Delete chat' }));
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining('saved screenshots'));
    expect(global.fetch).not.toHaveBeenCalledWith('/agent/chat_sessions/42', expect.anything());
    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('menuitem', { name: 'Delete chat' }));
    await waitFor(() => expect(mockPrepareNewChat).toHaveBeenCalled());
    expect(global.fetch).toHaveBeenCalledWith('/agent/chat_sessions/42', { method: 'DELETE' });
    expect(window.localStorage.getItem('geist.chatTitles')).toBe('{}');
    expect(mockRefreshChatSessions).toHaveBeenCalled();
  });

  async function openCitation(changed: boolean) {
    HTMLElement.prototype.scrollIntoView = jest.fn();
    mockUseRealTranscript = true;
    const ref = { number: 1, chat_id: 77, source_id: 'a'.repeat(64) };
    const target = { ...ref, role: 'user', title: 'Earlier chat', timestamp: null,
      turn_id: 'original', turn_index: 1, snippet: 'A blue cover' };
    const history = Array.from({ length: 23 }, (_, i) => ({
      turn_id: i === 1 && !changed ? 'original' : String(i),
      user: i === 1 ? 'A blue cover' : String(i), ai: 'Answer',
    }));
    const answer = { user: 'What color?', ai: 'Blue [1]', run_id: 'answer', status: 'completed',
      tool_calls: [{ id: 'call', name: 'history.search', status: 'succeeded', preview: { sources: [ref] } }] };
    global.fetch = jest.fn(async url => {
      const body = String(url).endsWith('/resolve') ? target
        : String(url).includes('/42/') ? { total_messages: 1, chat_history: [answer] }
        : { total_messages: 23, chat_history: String(url).includes('page=2') ? history.slice(0, 3) : history.slice(3) };
      return { ok: true, json: async () => body } as Response;
    });
    render(<MemoryRouter initialEntries={['/chat/42']}><Routes>
      <Route path="/chat/:chatId" element={<Chat />} />
    </Routes></MemoryRouter>);
    fireEvent.click(await screen.findByRole('button', { name: 'Preview source 1' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Open original message' }));
  }

  it('focuses the cited user message on an older page', async () => {
    await openCitation(false);
    expect(await screen.findByText('A blue cover')).toHaveFocus();
  });

  it('refreshes same-chat citations even while an older page is loading', async () => {
    mockUseRealTranscript = true;
    HTMLElement.prototype.scrollIntoView = jest.fn();
    const ref = { number: 1, chat_id: 42, source_id: 'a'.repeat(64) };
    const target = { ...ref, role: 'user', title: 'Notes', timestamp: null,
      turn_id: 'persisted', turn_index: 19, snippet: 'A blue cover' };
    const answer = { user: 'What color?', ai: 'Blue [1]', run_id: 'answer', status: 'completed',
      tool_calls: [{ id: 'call', name: 'history.search', status: 'succeeded', preview: { sources: [ref] } }] };
    let finish!: (value: Response) => void;
    const older = new Promise<Response>(resolve => { finish = resolve; });
    let firstPageReads = 0;
    const response = (body: unknown) => ({ ok: true, json: async () => body } as Response);
    global.fetch = jest.fn(async url => {
      if (String(url).endsWith('/resolve')) return response(target);
      if (String(url).includes('page=2')) return older;
      firstPageReads += 1;
      return response({ total_messages: 21, chat_history: [
        ...Array.from({ length: 18 }, (_, i) => ({ user: String(i), ai: 'Answer' })),
        { user: target.snippet, ai: 'OK', turn_id: firstPageReads > 1 ? target.turn_id : undefined },
        answer,
      ] });
    });
    render(<MemoryRouter initialEntries={['/chat/42']}><Routes>
      <Route path="/chat/:chatId" element={<Chat />} />
    </Routes></MemoryRouter>);
    fireEvent.click(await screen.findByRole('button', { name: 'Preview source 1' }));
    expect(global.fetch).toHaveBeenCalledWith(expect.stringContaining('page=2'));
    fireEvent.click(await screen.findByRole('button', { name: 'Open original message' }));
    await act(async () => { finish(response({ total_messages: 21, chat_history: [{ user: 'Old', ai: 'OK' }] })); });
    await waitFor(() => expect(screen.getByText('A blue cover')).toHaveFocus());
    expect(firstPageReads).toBe(2);
    expect(screen.queryByText(/matching message is no longer available/)).not.toBeInTheDocument();
  });

  it('does not focus a replacement turn at the same offset', async () => {
    await openCitation(true);
    expect(await screen.findByText('The matching message is no longer available.')).toBeInTheDocument();
    expect(screen.getByText('A blue cover')).not.toHaveFocus();
  });

  it('opens a matching assistant message on an older page from a new chat', async () => {
    const originalFetch = global.fetch;
    const oldScroll = HTMLElement.prototype.scrollIntoView;
    HTMLElement.prototype.scrollIntoView = jest.fn();
    const history = Array.from({ length: 23 }, (_, i) => ({ user: String(i), ai: 'Answer' }));
    global.fetch = jest.fn(async (url) => {
      const body = String(url).endsWith('/search')
        ? { matches: [{ chat_id: 77, turn_index: 1, role: 'ai', title: 'Old chat', snippet: 'shipment' }], before_chat_id: null }
        : { total_messages: 23, chat_history: String(url).includes('page=2') ? history.slice(0, 3) : history.slice(3) };
      return { ok: true, json: async () => body } as Response;
    });
    try {
      render(<MemoryRouter initialEntries={['/chat']}><Routes>
        <Route path="/chat" element={<Chat />} /><Route path="/chat/:chatId" element={<Chat />} />
      </Routes></MemoryRouter>);
      fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
      fireEvent.change(screen.getByPlaceholderText('Search chats'), { target: { value: 'shipment' } });
      fireEvent.click(await screen.findByRole('button', { name: /Old chat.*shipment/ }));
      await waitFor(() => expect(screen.getByTestId('assistant-turn-1')).toHaveFocus());
    } finally {
      global.fetch = originalFetch;
      HTMLElement.prototype.scrollIntoView = oldScroll;
    }
  });
  it.each(['local', 'online'])('passes the saved %s runtime to the voice input', (agentType) => {
    mockUserSettings = { default_agent_type: agentType };
    render(<MemoryRouter initialEntries={['/chat']}><Chat /></MemoryRouter>);
    expect(screen.getByLabelText('Message')).toHaveAttribute('data-agent-type', agentType);
  });

  it('preserves the reading position during streaming and resumes following on request', () => {
    mockActiveTurn = { run_id: 'stream', prompt: 'Hello', message: 'First', origin_chat_id: null, chat_id: null };
    const tree = () => <MemoryRouter><Chat /></MemoryRouter>;
    const view = render(tree());
    const scroll = screen.getByRole('region', { name: 'Conversation history' });
    let height = 1000;
    Object.defineProperties(scroll, {
      scrollHeight: { get: () => height },
      clientHeight: { value: 300 },
    });
    scroll.scrollTop = 200;
    fireEvent.scroll(scroll);
    height = 1200;
    mockActiveTurn = { ...mockActiveTurn, message: 'More streamed text' };
    view.rerender(tree());
    expect(scroll.scrollTop).toBe(200);
    fireEvent.click(screen.getByRole('button', { name: 'Jump to latest' }));
    expect(scroll.scrollTop).toBe(1200);
    expect(screen.queryByRole('button', { name: 'Jump to latest' })).not.toBeInTheDocument();
    height = 1400;
    mockActiveTurn = { ...mockActiveTurn, message: 'Still streaming' };
    view.rerender(tree());
    expect(scroll.scrollTop).toBe(1400);
  });

  it('follows streamed text when the reader is near the bottom', () => {
    mockActiveTurn = { run_id: 'stream', prompt: 'Hello', message: 'First', origin_chat_id: null, chat_id: null };
    const tree = () => <MemoryRouter><Chat /></MemoryRouter>;
    const view = render(tree());
    const scroll = screen.getByRole('region', { name: 'Conversation history' });
    let height = 1000;
    Object.defineProperties(scroll, {
      scrollHeight: { get: () => height },
      clientHeight: { value: 300 },
    });
    scroll.scrollTop = 675;
    fireEvent.scroll(scroll);
    height = 1200;
    mockActiveTurn = { ...mockActiveTurn, message: 'More streamed text' };
    view.rerender(tree());
    expect(scroll.scrollTop).toBe(1200);
    expect(screen.queryByRole('button', { name: 'Jump to latest' })).not.toBeInTheDocument();
  });

  it('preserves the current offset when older history arrives after the reader moves', async () => {
    const originalFetch = global.fetch;
    let resolveOlder!: (response: unknown) => void;
    const messages = Array.from({ length: 20 }, (_, index) => ({ user: `Message ${index}`, ai: 'Reply' }));
    global.fetch = jest.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => ({ chat_history: messages, total_messages: 40 }) })
      .mockImplementationOnce(() => new Promise(resolve => { resolveOlder = resolve; }));
    let scroll: HTMLElement;
    const rect = jest.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const index = this.getAttribute('data-index');
      const top = index === null ? 0 : Number(index) * 25 - scroll.scrollTop;
      return { top, bottom: top + 25 } as DOMRect;
    });
    try {
      render(
        <MemoryRouter initialEntries={['/chat/42']}>
          <Routes><Route path="/chat/:chatId" element={<Chat />} /></Routes>
        </MemoryRouter>,
      );
      scroll = screen.getByRole('region', { name: 'Conversation history' });
      Object.defineProperties(scroll, {
        // An extra 200px below the anchor must not count as prepended history.
        scrollHeight: { get: () => screen.getByText('Chat transcript').getAttribute('data-message-count') === '40' ? 1700 : 1000 },
        clientHeight: { value: 300 },
      });
      await waitFor(() => expect(screen.getByText('Chat transcript')).toHaveAttribute('data-message-count', '20'));
      expect(scroll.scrollTop).toBe(1000);
      scroll.scrollTop = 5;
      fireEvent.scroll(scroll);
      expect(global.fetch).toHaveBeenCalledTimes(2);
      expect(scroll.scrollTop).toBe(5);
      scroll.scrollTop = 80;
      fireEvent.scroll(scroll);
      await act(async () => {
        resolveOlder({ ok: true, json: async () => ({ chat_history: messages, total_messages: 40 }) });
      });
      expect(scroll.scrollTop).toBe(580);
      expect(screen.getByRole('button', { name: 'Jump to latest' })).toBeInTheDocument();
    } finally {
      rect.mockRestore();
      global.fetch = originalFetch;
    }
  });

  it.each(['send', 'new chat'])('resumes following on %s while scrolled up', async (action) => {
    render(<MemoryRouter><Chat /></MemoryRouter>);
    const scroll = screen.getByRole('region', { name: 'Conversation history' });
    Object.defineProperties(scroll, { scrollHeight: { value: 1000 }, clientHeight: { value: 300 } });
    scroll.scrollTop = 200;
    fireEvent.scroll(scroll);
    await act(async () => {
      if (action === 'send') {
        fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'Hello' } });
        fireEvent.keyDown(screen.getByLabelText('Message'), { key: 'Enter' });
      } else {
        fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
      }
    });
    expect(scroll.scrollTop).toBe(1000);
    expect(screen.queryByRole('button', { name: 'Jump to latest' })).not.toBeInTheDocument();
  });

  it('removes the jump button from keyboard navigation when history is expanded', () => {
    render(<MemoryRouter><Chat /></MemoryRouter>);
    const scroll = screen.getByRole('region', { name: 'Conversation history' });
    Object.defineProperties(scroll, { scrollHeight: { value: 1000 }, clientHeight: { value: 300 } });
    scroll.scrollTop = 200;
    fireEvent.scroll(scroll);
    expect(screen.getByRole('button', { name: 'Jump to latest' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
    expect(screen.queryByRole('button', { name: 'Jump to latest', hidden: true })).not.toBeInTheDocument();
  });

  it('ignores a pending history response after switching chats', async () => {
    const originalFetch = global.fetch;
    let resolveOld!: (response: unknown) => void;
    global.fetch = jest.fn()
      .mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve; }))
      .mockResolvedValueOnce({ ok: true, json: async () => ({ chat_history: [{ user: 'New chat', ai: 'Reply' }], total_messages: 1 }) });
    try {
      render(<MemoryRouter initialEntries={['/chat/42']}>
        <Link to="/chat/43">Switch chat</Link>
        <Routes><Route path="/chat/:chatId" element={<Chat />} /></Routes>
      </MemoryRouter>);
      fireEvent.click(screen.getByRole('link', { name: 'Switch chat' }));
      await waitFor(() => expect(screen.getByText('Chat transcript')).toHaveAttribute('data-message-count', '1'));
      await act(async () => {
        resolveOld({ ok: true, json: async () => ({ chat_history: [{ user: 'Old' }, { user: 'Old again' }], total_messages: 2 }) });
      });
      expect(screen.getByText('Chat transcript')).toHaveAttribute('data-message-count', '1');
    } finally {
      global.fetch = originalFetch;
    }
  });

  it('retries the failed history page instead of skipping it', async () => {
    const originalFetch = global.fetch;
    const error = jest.spyOn(console, 'error').mockImplementation(() => {});
    const messages = Array.from({ length: 20 }, () => ({ user: 'Hello', ai: 'Reply' }));
    global.fetch = jest.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => ({ chat_history: messages, total_messages: 60 }) })
      .mockRejectedValueOnce(new Error('Network failure'))
      .mockResolvedValueOnce({ ok: true, json: async () => ({ chat_history: messages, total_messages: 60 }) });
    try {
      render(<MemoryRouter initialEntries={['/chat/42']}>
        <Routes><Route path="/chat/:chatId" element={<Chat />} /></Routes>
      </MemoryRouter>);
      const scroll = screen.getByRole('region', { name: 'Conversation history' });
      Object.defineProperties(scroll, { scrollHeight: { value: 1000 }, clientHeight: { value: 300 } });
      await waitFor(() => expect(screen.getByText('Chat transcript')).toHaveAttribute('data-message-count', '20'));
      scroll.scrollTop = 5;
      fireEvent.scroll(scroll);
      await waitFor(() => expect(error).toHaveBeenCalled());
      expect(global.fetch).toHaveBeenCalledTimes(2);
      fireEvent.scroll(scroll);
      await waitFor(() => expect(screen.getByText('Chat transcript')).toHaveAttribute('data-message-count', '40'));
      expect(global.fetch).toHaveBeenNthCalledWith(3, '/agent/chat_history/42/paginated?page=2&page_size=20');
      expect(screen.getByText('Chat transcript')).toHaveAttribute('data-message-count', '40');
    } finally {
      global.fetch = originalFetch;
      error.mockRestore();
    }
  });

  it('offers a retry when the local model catalogue cannot be loaded', () => {
    mockUserSettings = {
      default_agent_type: 'local',
      default_local_model: 'Qwen/Qwen3.8-27B',
    };
    mockLocalArtifactsError = 'Local model status failed';

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    expect(screen.getByRole('alert')).toHaveTextContent('Models unavailable');
    expect(screen.getByLabelText('Message')).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(mockRefreshLocalArtifacts).toHaveBeenCalledTimes(1);
  });

  it('blocks chat and surfaces local runtime failures before submission', () => {
    mockUserSettings = {
      default_agent_type: 'local',
      default_local_model: 'Qwen/Qwen3.8-27B',
    };
    mockLocalRuntimeStatus = {
      model_id: 'Qwen/Qwen3.8-27B',
      state: 'failed',
      detail: 'Installed model files are missing.',
    };
    mockLocalArtifact = {
      id: 'qwen3.8-27b-4bit-mlx',
      model_id: 'Qwen/Qwen3.8-27B',
      status: 'installed',
      supported: true,
    };

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    expect(screen.getByRole('dialog')).toHaveTextContent('Model failed to load');
    expect(screen.getByRole('dialog')).toHaveTextContent('Installed model files are missing.');
    expect(screen.getByLabelText('Message')).toBeDisabled();
    expect(screen.getByLabelText('Message')).toHaveAttribute('placeholder', 'Model unavailable');
    expect(screen.getByRole('link', { name: 'Choose model' }))
      .toHaveAttribute('href', '/models');
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(mockRetryLocalRuntime).toHaveBeenCalledTimes(1);
  });

  it('opens memory failures once per attempt and reopens from the composer badge', () => {
    mockUserSettings = { default_agent_type: 'local', default_local_model: 'test/model' };
    mockLocalArtifact = { id: 'artifact', model_id: 'test/model', status: 'installed', supported: true };
    mockLocalRuntimeStatus = {
      model_id: 'test/model', state: 'failed', updated_at: 'attempt-1',
      error_code: 'gpu_memory', detail: 'Enable Allow system RAM in Settings > Models.',
      can_offload_to_system_ram: true,
    };
    const tree = <MemoryRouter><Chat /></MemoryRouter>;
    const view = render(tree);
    expect(screen.getByRole('dialog', { name: 'Not enough GPU memory' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Memory settings' })).toHaveAttribute('href', '/settings#models');
    fireEvent.click(screen.getByRole('button', { name: 'Close model error' }));
    view.rerender(tree);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'See more…' }));
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    mockLocalRuntimeStatus = { ...mockLocalRuntimeStatus, updated_at: 'attempt-2' };
    view.rerender(<MemoryRouter><Chat /></MemoryRouter>);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
  });

  it.each([
    ['gpu_memory', true, 'Not enough GPU memory'],
    ['gpu_memory', false, 'Not enough GPU memory'],
    ['unified_memory', false, 'Not enough memory'],
    ['system_memory', false, 'Not enough system memory'],
  ])('only offers offloading when the runtime permits it (%s, %s)', (code, canOffload, title) => {
    mockUserSettings = { default_agent_type: 'local', default_local_model: 'test/model' };
    mockLocalArtifact = { id: 'artifact', model_id: 'test/model', status: 'installed', supported: true };
    mockLocalRuntimeStatus = {
      model_id: 'test/model', state: 'failed', updated_at: 'attempt-1',
      error_code: code, can_offload_to_system_ram: canOffload,
      detail: canOffload ? 'Enable Allow system RAM in Settings > Models.'
        : 'Close other applications or choose a smaller model.',
    };
    render(<MemoryRouter><Chat /></MemoryRouter>);
    const dialog = screen.getByRole('dialog', { name: title as string });
    expect(within(dialog).queryAllByRole('link', { name: 'Memory settings' }))
      .toHaveLength(Number(canOffload));
    expect(within(dialog).queryAllByText(/Allow system RAM/)).toHaveLength(Number(canOffload));
  });

  it('shows generation memory failures in the modal and clears the attempt on retry', () => {
    mockUserSettings = { default_agent_type: 'local', default_local_model: 'test/model' };
    mockLocalArtifact = { id: 'artifact', model_id: 'test/model', status: 'installed', supported: true };
    mockLocalRuntimeStatus = { model_id: 'test/model', state: 'ready' };
    mockActiveTurn = {
      run_id: 'oom-run', prompt: 'Hello', message: 'Partial reply',
      origin_chat_id: null, chat_id: null, status: 'failed', tool_calls: [], artifacts: [],
      model_load: {
        model_id: 'test/model', state: 'failed', updated_at: 'attempt-1',
        error_code: 'unified_memory', can_offload_to_system_ram: false,
        detail: 'There is not enough shared memory to continue this response.',
      },
    };
    render(<MemoryRouter><Chat /></MemoryRouter>);
    expect(screen.getByRole('dialog', { name: 'Not enough memory' })).toBeInTheDocument();
    expect(screen.getByLabelText('Message')).toBeDisabled();
    expect(screen.queryByRole('status', { name: 'Model loading status' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Close model error' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'See more…' }));
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(mockRetryLocalRuntime).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'See more…' })).not.toBeInTheDocument();
    expect(screen.getByLabelText('Message')).not.toBeDisabled();
  });

  it('retires a generation failure when a newer artifact load becomes ready', () => {
    mockUserSettings = { default_agent_type: 'local', default_local_model: 'test/model', default_local_artifact_id: 'large' };
    mockLocalArtifact = { id: 'large', model_id: 'test/model', status: 'installed', supported: true };
    mockLocalRuntimeStatus = { model_id: 'test/model', state: 'ready', updated_at: '2026-09-12T00:00:00Z' };
    mockActiveTurn = {
      run_id: 'oom-run', prompt: 'Hello', message: '', origin_chat_id: null, chat_id: null,
      status: 'failed', tool_calls: [], artifacts: [],
      model_load: {
        model_id: 'test/model', state: 'failed', updated_at: '2026-09-12T00:00:10Z',
        error_code: 'unified_memory', detail: 'Not enough memory',
      },
    };
    const view = render(<MemoryRouter><Chat /></MemoryRouter>);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    mockUserSettings = { ...mockUserSettings, default_local_artifact_id: 'small' };
    mockLocalArtifact = { ...mockLocalArtifact, id: 'small' };
    mockLocalRuntimeStatus = { ...mockLocalRuntimeStatus, state: 'loading', updated_at: '2026-09-12T00:00:20Z' };
    view.rerender(<MemoryRouter><Chat /></MemoryRouter>);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    mockLocalRuntimeStatus = { ...mockLocalRuntimeStatus, state: 'ready', updated_at: '2026-09-12T00:00:30Z' };
    view.rerender(<MemoryRouter><Chat /></MemoryRouter>);
    expect(screen.getByLabelText('Message')).not.toBeDisabled();
    expect(screen.queryByRole('button', { name: 'See more…' })).not.toBeInTheDocument();
  });

  it.each(['different-model', 'different-chat'])('ignores a generation failure from a %s', (scope) => {
    mockUserSettings = { default_agent_type: 'local', default_local_model: 'test/model' };
    mockLocalArtifact = { id: 'artifact', model_id: 'test/model', status: 'installed', supported: true };
    mockLocalRuntimeStatus = { model_id: 'test/model', state: 'ready' };
    mockActiveTurn = {
      run_id: 'oom-run', prompt: 'Hello', message: '',
      origin_chat_id: scope === 'different-chat' ? 99 : null,
      chat_id: scope === 'different-chat' ? 99 : null,
      status: 'failed', tool_calls: [], artifacts: [],
      model_load: {
        model_id: scope === 'different-model' ? 'previous/model' : 'test/model',
        state: 'failed', updated_at: 'attempt-1', error_code: 'unified_memory',
        detail: 'Not enough memory',
      },
    };
    render(<MemoryRouter><Chat /></MemoryRouter>);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Message')).not.toBeDisabled();
  });

  it('uses concise language when the selected model is not installed', () => {
    mockUserSettings = {
      default_agent_type: 'local',
      default_local_model: 'Qwen/Qwen3.8-27B',
      default_local_artifact_id: 'qwen3.8-27b-4bit-mlx',
    };
    mockLocalArtifact = {
      id: 'qwen3.8-27b-4bit-mlx',
      model_id: 'Qwen/Qwen3.8-27B',
      status: 'not_installed',
      supported: true,
    };

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    expect(screen.getByRole('status')).toHaveTextContent('Model not installed');
    expect(screen.getByLabelText('Message')).toHaveAttribute('placeholder', 'Model not installed');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('does not add a verbose chat notice while the install chip is active', () => {
    mockUserSettings = {
      default_agent_type: 'local',
      default_local_model: 'Qwen/Qwen3.8-27B',
      default_local_artifact_id: 'qwen3.8-27b-4bit-mlx',
    };
    mockLocalArtifact = {
      id: 'qwen3.8-27b-4bit-mlx',
      model_id: 'Qwen/Qwen3.8-27B',
      status: 'downloading',
      supported: true,
    };

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    expect(screen.getByLabelText('Message')).toHaveAttribute('placeholder', 'Installing model…');
    expect(screen.queryByText(/local model is not ready/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('keeps cancellation quiet while the selector chip finishes it', () => {
    mockUserSettings = {
      default_agent_type: 'local',
      default_local_model: 'Qwen/Qwen3.8-27B',
      default_local_artifact_id: 'qwen3.8-27b-4bit-mlx',
    };
    mockLocalArtifact = {
      id: 'qwen3.8-27b-4bit-mlx',
      model_id: 'Qwen/Qwen3.8-27B',
      status: 'cancelling',
      supported: true,
    };

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    expect(screen.getByLabelText('Message')).toHaveAttribute('placeholder', 'Cancelling…');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('shows one actionable install error', () => {
    mockUserSettings = {
      default_agent_type: 'local',
      default_local_model: 'Qwen/Qwen3.8-27B',
      default_local_artifact_id: 'qwen3.8-27b-4bit-mlx',
    };
    mockLocalArtifact = {
      id: 'qwen3.8-27b-4bit-mlx',
      model_id: 'Qwen/Qwen3.8-27B',
      status: 'failed',
      error: 'Not enough space to finish installing this model.',
      supported: true,
    };

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    expect(screen.getByRole('alert')).toHaveTextContent('Install failed');
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Not enough space to finish installing this model.',
    );
    expect(screen.getByLabelText('Message')).toHaveAttribute('placeholder', 'Install failed');
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(mockDownloadLocalArtifact).toHaveBeenCalledTimes(1);
  });

  it('shows loading immediately while an installed model starts', () => {
    mockUserSettings = {
      default_agent_type: 'local',
      default_local_model: 'Qwen/Qwen3.8-27B',
      default_local_artifact_id: 'qwen3.8-27b-4bit-mlx',
    };
    mockLocalArtifact = {
      id: 'qwen3.8-27b-4bit-mlx',
      model_id: 'Qwen/Qwen3.8-27B',
      status: 'installed',
      supported: true,
    };

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    expect(screen.getByText('Loading model…')).toBeInTheDocument();
    expect(screen.getByLabelText('Message')).toHaveAttribute('placeholder', '');
  });

  it('only reserves the external scrollbar rail while the transcript overflows', () => {
    const resizeObserver = installResizeObserverMock();
    const { unmount } = render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    try {
      const chat = screen.getByRole('group', { name: 'Chat workspace' });
      const transcript = screen.getByRole('region', { name: 'Conversation history' });
      expect(chat).not.toHaveClass('chat-scrollbar-visible');

      let scrollHeight = 700;
      Object.defineProperty(transcript, 'clientHeight', {
        configurable: true,
        get: () => 500,
      });
      Object.defineProperty(transcript, 'scrollHeight', {
        configurable: true,
        get: () => scrollHeight,
      });

      act(() => resizeObserver.trigger(transcript as HTMLDivElement));
      expect(chat).toHaveClass('chat-scrollbar-visible');

      scrollHeight = 500;
      act(() => resizeObserver.trigger(transcript as HTMLDivElement));
      expect(chat).not.toHaveClass('chat-scrollbar-visible');
    } finally {
      unmount();
      resizeObserver.restore();
    }
  });

  it('only adds an external scrollbar gap while the chat drawer overflows', () => {
    const resizeObserver = installResizeObserverMock();
    const { unmount } = render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    try {
      const drawer = screen.getByRole('complementary', { name: 'Chat sessions' });
      const drawerScroll = within(drawer).getByRole('group', { name: 'Session controls' });
      expect(drawer).not.toHaveClass('stage-panel-scrollbar-visible');

      fireEvent.click(within(drawer).getByRole('button', { name: 'Expand chat history' }));

      let scrollHeight = 700;
      Object.defineProperty(drawerScroll, 'clientHeight', {
        configurable: true,
        get: () => 500,
      });
      Object.defineProperty(drawerScroll, 'scrollHeight', {
        configurable: true,
        get: () => scrollHeight,
      });

      act(() => resizeObserver.trigger(drawerScroll as HTMLDivElement));
      expect(drawer).toHaveClass('stage-panel-scrollbar-visible');

      scrollHeight = 500;
      act(() => resizeObserver.trigger(drawerScroll as HTMLDivElement));
      expect(drawer).not.toHaveClass('stage-panel-scrollbar-visible');
    } finally {
      unmount();
      resizeObserver.restore();
    }
  });

  it('morphs from compact chat controls into the chat-sized history panel', () => {
    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    const drawer = screen.getByRole('complementary', { name: 'Chat sessions' });
    const composer = screen.getByRole('textbox', { name: 'Message' });
    expect(drawer).toHaveAttribute('data-state', 'minimized');
    expect(drawer).toHaveClass('stage-panel-minimized');
    expect(composer).toBeInTheDocument();
    const newChatButton = within(drawer).getByRole('button', { name: 'New chat' });
    expect(newChatButton).toBeInTheDocument();
    expect(newChatButton).toHaveTextContent('New Chat');
    expect(within(drawer).getByRole('button', { name: 'Expand chat history' })).toBeInTheDocument();
    expect(within(drawer).queryByRole('button', { name: 'Search chats' })).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Chats' })).not.toBeInTheDocument();

    fireEvent.click(within(drawer).getByRole('button', { name: 'Expand chat history' }));

    expect(drawer).toHaveAttribute('data-state', 'expanded');
    expect(drawer).toHaveClass('stage-panel-expanded');
    expect(screen.queryByRole('textbox', { name: 'Message' })).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Chats' })).toBeInTheDocument();
    expect(screen.getByPlaceholderText('Search chats')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Research/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'New private folder' })).toBeInTheDocument();
    expect(screen.getByText('Recent chats')).toBeInTheDocument();
    expect(screen.getByText(/Plan Geist drawer behavior/i)).toBeInTheDocument();
    expect(window.localStorage.getItem('geist.chatDrawerState')).toBe('expanded');

    fireEvent.click(screen.getByRole('button', { name: 'Close chat history' }));

    expect(drawer).toHaveAttribute('data-state', 'minimized');
    expect(drawer).toHaveClass('stage-panel-minimized');
    expect(screen.getByRole('textbox', { name: 'Message' })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Chats' })).not.toBeInTheDocument();
    expect(window.localStorage.getItem('geist.chatDrawerState')).toBe('minimized');
    expect(screen.getByRole('button', { name: /^Memory settings:/ })).toBeInTheDocument();
    expect(screen.queryByRole('switch')).not.toBeInTheDocument();
  });

  it('edits a chat name and persists it locally', () => {
    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
    fireEvent.click(screen.getByRole('button', {
      name: 'Chat options for Plan Geist drawer behavior',
    }));
    fireEvent.click(screen.getByRole('menuitem', { name: 'Rename' }));

    const titleInput = screen.getByRole('textbox', { name: 'Chat name' });
    fireEvent.change(titleInput, { target: { value: 'Drawer polish' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save chat name' }));

    expect(screen.getByText('Drawer polish')).toBeInTheDocument();
    expect(JSON.parse(window.localStorage.getItem('geist.chatTitles') || '{}')).toEqual({ '42': 'Drawer polish' });
  });

  it('inherits the selected folder when starting a new chat', () => {
    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
    fireEvent.click(screen.getByRole('button', { name: /Research/ }));
    fireEvent.click(screen.getByRole('button', { name: 'New Chat' }));

    expect(mockPrepareNewChat).toHaveBeenCalledWith({
      kind: 'folder',
      folderId: 9,
    });
  });

  it('omits folder management from the memory menu when the drawer is already open', () => {
    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
    fireEvent.click(screen.getByRole('button', { name: /^Memory settings:/ }));

    expect(screen.queryByRole('menuitem', { name: /Manage folders/ })).not.toBeInTheDocument();
  });

  it('refreshes chat sessions and folder counts when a turn completes', async () => {
    mockCompletedTurn = {
      run_id: 'run-42',
      prompt: 'Remember the launch date',
      message: 'Saved',
      origin_chat_id: null,
      chat_id: 42,
    };

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(mockRefreshChatSessions).toHaveBeenCalledTimes(1);
    });
    expect(mockRefreshFolders).toHaveBeenCalledTimes(1);
  });

  it('moves a chat into a folder from its row menu after confirmation', async () => {
    jest.spyOn(window, 'confirm').mockReturnValue(true);
    mockSetChatFolder.mockResolvedValueOnce(true);
    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
    fireEvent.click(screen.getByRole('button', {
      name: 'Chat options for Plan Geist drawer behavior',
    }));
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Research' }));

    expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining(
      "existing summary and future saved memory will be available",
    ));
    await waitFor(() => {
      expect(mockSetChatFolder).toHaveBeenCalledWith(42, 9);
    });
    await waitFor(() => {
      expect(mockRefreshChatSessions).toHaveBeenCalledTimes(1);
    });
  });

  it('supports keyboard navigation and focus restoration in a chat row menu', () => {
    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Chat />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Expand chat history' }));
    const trigger = screen.getByRole('button', {
      name: 'Chat options for Plan Geist drawer behavior',
    });
    fireEvent.click(trigger);

    const renameItem = screen.getByRole('menuitem', { name: 'Rename' });
    expect(renameItem).toHaveFocus();
    fireEvent.keyDown(renameItem, { key: 'ArrowDown' });
    expect(screen.getByRole('menuitemradio', { name: 'No folder' })).toHaveFocus();

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('menu', {
      name: 'Plan Geist drawer behavior options',
    })).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
  });
});
