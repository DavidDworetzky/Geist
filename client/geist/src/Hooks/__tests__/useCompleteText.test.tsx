import { act, renderHook, waitFor } from '@testing-library/react';
import { TextDecoder } from 'util';
import useCompleteText, {
  chatStreamReducer,
  initialChatStreamState,
} from '../useCompleteText';
import { UserSettings } from '../useUserSettings';


Object.defineProperty(global, 'TextDecoder', {
  value: TextDecoder,
  writable: true,
});

const encode = (value: string): Uint8Array => new Uint8Array(Buffer.from(value));

const streamingResponse = (chunks: string[]): Response => {
  let index = 0;
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: jest.fn(async () => {
          if (index >= chunks.length) {
            return { done: true, value: undefined };
          }
          return { done: false, value: encode(chunks[index++]) };
        }),
      }),
    },
  } as unknown as Response;
};

const localSettings = {
  default_agent_type: 'local',
  default_local_model: 'meta-llama/Meta-Llama-3.1-8B-Instruct',
} as UserSettings;

const pendingStreamingResponse = (signal?: AbortSignal | null): Response => ({
  ok: true,
  body: {
    getReader: () => ({
      read: jest.fn(() => new Promise((_, reject) => {
        signal?.addEventListener('abort', () => {
          const error = new Error('Aborted');
          error.name = 'AbortError';
          reject(error);
        }, { once: true });
      })),
    }),
  },
} as unknown as Response);

const flushAsyncWork = async () => {
  await act(async () => {
    await Promise.resolve();
  });
};

describe('chatStreamReducer', () => {
  it('retains the history search source mapping during streaming and final deduplication', () => {
    const preview = { sources: [{ number: 1, chat_id: 12, source_id: 'a'.repeat(64) }] };
    const call = { id: 'search', name: 'history.search', status: 'succeeded' as const, arguments: {}, preview };
    let state = chatStreamReducer(initialChatStreamState, { type: 'START', prompt: 'Recall', chatId: 2 });
    state = chatStreamReducer(state, { type: 'TOOL_UPSERT', toolCall: call });
    state = chatStreamReducer(state, { type: 'TOOL_UPSERT', toolCall: { id: call.id, status: 'succeeded' } });
    expect(state.activeTurn?.tool_calls[0].preview).toEqual(preview);
    state = chatStreamReducer(state, {
      type: 'FINAL', prompt: 'Recall',
      data: { message: ['Blue [1]'], chat_id: 2, run_id: 'answer', tool_calls: [call] },
    });
    expect(state.completedTurn?.tool_calls[0].preview).toEqual(preview);
  });
  it('reflects backend model loading state before the stream starts', () => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: 'START',
      prompt: 'Hello',
      chatId: null,
      startedAt: '2026-07-26T00:00:00Z',
    });

    state = chatStreamReducer(state, {
      type: 'MODEL_LOAD_STATUS',
      status: {
        model_id: 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        state: 'loading',
        detail: 'Loading cached weights.',
        started_at: '2026-07-26T00:00:00Z',
        updated_at: '2026-07-26T00:00:01Z',
      },
    });

    expect(state.activeTurn?.status).toBe('model_loading');
    expect(state.activeTurn?.model_load?.detail).toBe('Loading cached weights.');
  });

  it('ignores model status left over from an earlier turn', () => {
    const state = chatStreamReducer(chatStreamReducer(initialChatStreamState, {
      type: 'START',
      prompt: 'Try again',
      chatId: null,
      startedAt: '2026-07-26T00:01:00Z',
    }), {
      type: 'MODEL_LOAD_STATUS',
      status: {
        model_id: 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        state: 'failed',
        detail: 'Previous load failed.',
        started_at: '2026-07-26T00:00:00Z',
        updated_at: '2026-07-26T00:00:30Z',
      },
    });

    expect(state.activeTurn?.status).toBe('connecting');
    expect(state.activeTurn?.model_load).toBeUndefined();
    expect(state.error).toBeNull();
  });

  it.each([
    { type: 'ERROR' as const, message: 'Stream failed.' },
    { type: 'CANCELLED' as const },
  ])('clears model loading state on $type', (terminalAction) => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: 'START',
      prompt: 'Hello',
      chatId: null,
      startedAt: '2026-07-26T00:00:00Z',
    });
    state = chatStreamReducer(state, {
      type: 'MODEL_LOAD_STATUS',
      status: {
        model_id: 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        state: 'loading',
        detail: 'Loading cached weights.',
        started_at: '2026-07-26T00:00:01Z',
        updated_at: '2026-07-26T00:00:02Z',
      },
    });

    state = chatStreamReducer(state, terminalAction);

    expect(state.activeTurn?.model_load).toBeUndefined();
  });

  it('upserts repeated tool lifecycle events by id', () => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: 'START',
      prompt: 'Search for pi',
      chatId: null,
    });
    state = chatStreamReducer(state, {
      type: 'TOOL_UPSERT',
      toolCall: {
        id: 'call_1',
        name: 'search',
        arguments: { query: 'pi' },
        status: 'proposed',
        requires_per_call_approval: true,
        can_grant: true,
      },
    });
    state = chatStreamReducer(state, {
      type: 'TOOL_UPSERT',
      toolCall: { id: 'call_1', status: 'running' },
    });
    state = chatStreamReducer(state, {
      type: 'TOOL_UPSERT',
      toolCall: {
        id: 'call_1',
        status: 'succeeded',
        result_summary: 'Found it',
      },
    });

    expect(state.activeTurn?.tool_calls).toHaveLength(1);
    expect(state.activeTurn?.tool_calls[0]).toMatchObject({
      id: 'call_1',
      name: 'search',
      arguments: { query: 'pi' },
      status: 'succeeded',
      can_grant: true,
      result_summary: 'Found it',
      requires_per_call_approval: true,
    });
  });

  it('upserts repeated artifacts by id', () => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: 'START',
      prompt: 'Create a file',
      chatId: null,
    });
    state = chatStreamReducer(state, {
      type: 'ARTIFACT_UPSERT',
      artifact: {
        id: 'artifact_1',
        kind: 'text',
        mime_type: 'text/plain',
        filename: 'draft.txt',
        sha256: 'draft-hash',
      },
    });
    state = chatStreamReducer(state, {
      type: 'ARTIFACT_UPSERT',
      artifact: {
        id: 'artifact_1',
        kind: 'text',
        mime_type: 'text/plain',
        filename: 'final.txt',
        sha256: 'final-hash',
        url: 'https://example.com/final.txt',
      },
    });

    expect(state.activeTurn?.artifacts).toEqual([
      expect.objectContaining({
        id: 'artifact_1',
        filename: 'final.txt',
        sha256: 'final-hash',
        url: 'https://example.com/final.txt',
      }),
    ]);
  });

  it('keeps streamed plan progress through the final response', () => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: 'START',
      prompt: 'Build a feature',
      chatId: null,
    });
    state = chatStreamReducer(state, {
      type: 'PLAN_UPDATE',
      tasks: [{
        id: 'task-1',
        title: 'Implement it',
        acceptance_criteria: ['Test passes'],
        status: 'pending',
      }],
    });
    state = chatStreamReducer(state, {
      type: 'GOAL_UPDATE',
      orchestration: {
        agentic_mode: true,
        goal_status: 'complete',
        turns_used: 1,
        max_turns: 8,
        tasks: [{
          id: 'task-1',
          title: 'Implement it',
          acceptance_criteria: ['Test passes'],
          status: 'completed',
          evidence: 'Test passes',
        }],
      },
    });
    state = chatStreamReducer(state, {
      type: 'FINAL',
      prompt: 'Build a feature',
      data: { message: ['Done'], chat_id: 2 },
    });

    expect(state.completedTurn?.orchestration).toMatchObject({
      goal_status: 'complete',
      turns_used: 1,
      tasks: [expect.objectContaining({ status: 'completed' })],
    });
  });
});

describe('useCompleteText', () => {
  it('forwards approved images only on the requested turn and keeps just new IDs in history', async () => {
    const attachments = {
      image_ids: ['old'], images: ['data:image/png;base64,AA=='],
      image_consent: 'confirmed', temporary_images: false,
    };
    const fetchMock = jest.fn()
      .mockResolvedValueOnce(streamingResponse([
        'event: final\ndata: {"message":"pictured","chat_id":7,"image_ids":["new"]}\n\n',
      ]))
      .mockResolvedValueOnce(streamingResponse([
        'event: final\ndata: {"message":"text","chat_id":7}\n\n',
      ]));
    global.fetch = fetchMock;
    const { result } = renderHook(() => useCompleteText());
    await act(async () => { await result.current.completeText('Compare', 7, undefined, { attachments }); });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toMatchObject(attachments);
    expect(result.current.completedTurn?.image_ids).toEqual(['new']);
    expect(JSON.stringify(result.current.completedTurn)).not.toContain('base64');
    await act(async () => { await result.current.completeText('Next'); });
    expect(fetchMock.mock.calls[1][1].body).not.toMatch(/images|image_ids|image_consent/);
  });

  it('reports rejected image requests without echoing the image payload', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: false, json: async () => ({ detail: 'Provider changed. Please confirm again.' }),
    });
    const { result } = renderHook(() => useCompleteText());
    await act(async () => {
      await result.current.completeText('Look', 1, undefined, { attachments: {
        images: ['data:image/png;base64,AA=='], image_ids: [], image_consent: null, temporary_images: false,
      } });
    });
    expect(result.current.error).toBe('Provider changed. Please confirm again.');
  });

  it('sends only explicit pins and turn options, and reports revoked skills without retrying', async () => {
    const request = jest.fn().mockResolvedValue({
      ok: false, status: 422, json: async () => ({ detail: 'Skill no longer available.' }),
    });
    global.fetch = request;
    const { result } = renderHook(() => useCompleteText());
    const skill = { skill_id: 'a'.repeat(32), revision: 2, name: 'Private name', instructions: 'Hidden' };
    const onRejected = jest.fn();
    const runOptions = { profile: 'no_tools' as const, max_turns: 1, max_tool_calls: 0, timeout_seconds: 15 };
    await act(async () => {
      await result.current.completeText('Draft the outline', null, undefined, { skills: [skill], runOptions, onRejected });
    });
    expect(request).toHaveBeenCalledTimes(1);
    expect(JSON.parse(request.mock.calls[0][1].body)).toMatchObject({
      prompt: 'Draft the outline', skills: [{ skill_id: skill.skill_id, revision: 2 }], run_options: runOptions,
    });
    expect(request.mock.calls[0][1].body).not.toMatch(/Private name|Hidden/);
    expect(result.current.error).toBe('Skill no longer available.');
    expect(onRejected).toHaveBeenCalledTimes(1);
    await act(async () => {
      await result.current.completeText('Side question', null, undefined, {
        skills: [skill], runOptions, sideContext: { context: [], local_only: true },
      });
    });
    expect(JSON.parse(request.mock.calls[1][1].body)).toEqual({
      prompt: 'Side question', context: [], local_only: true,
    });
  });

  it('never restores or resubmits a draft after a started or uncertain run', async () => {
    const request = jest.fn()
      .mockResolvedValueOnce(streamingResponse([
        'event: run_started\ndata: {"run_id":"started","chat_id":7}\n\n',
        'event: error\ndata: {"message":"The run stopped."}\n\n',
        'event: done\ndata: {"run_id":"started","chat_id":7}\n\n',
      ]))
      .mockResolvedValueOnce({ ok: false, status: 500, json: async () => ({ detail: 'Unknown outcome' }) })
      .mockRejectedValueOnce(new Error('Connection lost'));
    global.fetch = request;
    const { result } = renderHook(() => useCompleteText());
    const options = { skills: [{ skill_id: 'a'.repeat(32), revision: 1 }], onRejected: jest.fn() };
    for (const question of ['First', 'Second', 'Third']) {
      await act(async () => { await result.current.completeText(question, 7, undefined, options); });
    }
    expect(request).toHaveBeenCalledTimes(3);
    expect(options.onRejected).not.toHaveBeenCalled();
  });

  it('preserves a structured memory failure without a duplicate inline error', async () => {
    const memoryFailure = {
      model_id: 'test/model', state: 'failed', error_code: 'unified_memory',
      detail: 'Not enough shared memory to continue this response.',
      can_offload_to_system_ram: false, started_at: null, updated_at: '2026-09-12T00:00:00Z',
    };
    global.fetch = jest.fn().mockResolvedValue(streamingResponse([
      'event: run_started\ndata: {"run_id":"run_1","chat_id":7}\n\n',
      'event: delta\ndata: {"text":"Partial reply"}\n\n',
      `event: error\ndata: ${JSON.stringify({ message: memoryFailure.detail, model_load: memoryFailure, chat_id: 7 })}\n\n`,
      'event: done\ndata: {"run_id":"run_1","chat_id":7}\n\n',
    ]));
    const { result } = renderHook(() => useCompleteText());
    await act(async () => { await result.current.completeText('Hello'); });
    expect(result.current.loading).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.activeTurn).toMatchObject({
      status: 'failed', message: 'Partial reply', model_load: memoryFailure,
    });
  });

  beforeEach(() => {
    jest.restoreAllMocks();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('stops model status polling when the endpoint returns 404', async () => {
    jest.useFakeTimers();
    const fetchMock = jest.fn((url: RequestInfo | URL, options?: RequestInit) => {
      if (String(url).startsWith('/api/v1/models/status/')) {
        return Promise.resolve({ ok: false, status: 404 } as Response);
      }
      return Promise.resolve(pendingStreamingResponse(options?.signal));
    });
    global.fetch = fetchMock as typeof fetch;

    const { result, unmount } = renderHook(() => useCompleteText(localSettings));
    let completionPromise: Promise<void> = Promise.resolve();
    act(() => {
      completionPromise = result.current.completeText('Hello');
    });
    await flushAsyncWork();

    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/models/status/')))
      .toHaveLength(1);

    await act(async () => {
      jest.advanceTimersByTime(10000);
      await Promise.resolve();
    });
    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/models/status/')))
      .toHaveLength(1);

    unmount();
    await completionPromise;
  });

  it('backs off repeated model status polling failures', async () => {
    jest.useFakeTimers();
    const fetchMock = jest.fn((url: RequestInfo | URL, options?: RequestInit) => {
      if (String(url).startsWith('/api/v1/models/status/')) {
        return Promise.resolve({ ok: false, status: 503 } as Response);
      }
      return Promise.resolve(pendingStreamingResponse(options?.signal));
    });
    global.fetch = fetchMock as typeof fetch;

    const { result, unmount } = renderHook(() => useCompleteText(localSettings));
    let completionPromise: Promise<void> = Promise.resolve();
    act(() => {
      completionPromise = result.current.completeText('Hello');
    });
    await flushAsyncWork();
    const statusCallCount = () => fetchMock.mock.calls
      .filter(([url]) => String(url).includes('/models/status/')).length;

    expect(statusCallCount()).toBe(1);
    await act(async () => {
      jest.advanceTimersByTime(1000);
      await Promise.resolve();
    });
    expect(statusCallCount()).toBe(2);
    await act(async () => {
      jest.advanceTimersByTime(1999);
      await Promise.resolve();
    });
    expect(statusCallCount()).toBe(2);
    await act(async () => {
      jest.advanceTimersByTime(1);
      await Promise.resolve();
    });
    expect(statusCallCount()).toBe(3);
    await act(async () => {
      jest.advanceTimersByTime(4999);
      await Promise.resolve();
    });
    expect(statusCallCount()).toBe(3);
    await act(async () => {
      jest.advanceTimersByTime(1);
      await Promise.resolve();
    });
    expect(statusCallCount()).toBe(4);

    unmount();
    await completionPromise;
  });

  it('handles fragmented SSE and returns the authoritative final envelope', async () => {
    const toolCall = {
      id: 'call_1',
      name: 'search',
      arguments: { query: 'pi framework' },
      status: 'succeeded' as const,
      result_summary: 'Found documentation',
      artifact_ids: ['artifact_1'],
    };
    const artifact = {
      id: 'artifact_1',
      kind: 'text',
      mime_type: 'text/plain',
      filename: 'result.txt',
      sha256: 'abc123',
      url: 'https://example.com/result.txt',
    };
    const finalEnvelope = {
      run_id: 'run_1',
      message: ['Hello'],
      chat_id: 7,
      tool_calls: [toolCall],
      artifacts: [artifact],
    };
    const chunks = [
      'event: run_started\r\ndata: {"run_id":"run_1","chat_id":7}\r\n\r\nevent: delta\ndata: {"text":"Dra',
      'ft"}\n\nevent: tool_call\ndata: {"id":"call_1","name":"search","arguments":{"query":"pi framework"},"status":"proposed"}\n\n',
      'event: tool_call\ndata: {"id":"call_1","status":"running"}\n\nevent: artifact\ndata: {"id":"artifact_1","kind":"text",',
      '"mime_type":"text/plain","filename":"result.txt","sha256":"abc123","url":"https://example.com/result.txt"}\n\n',
      `event: tool_call\ndata: ${JSON.stringify(toolCall)}\n\nevent: final\ndata: ${JSON.stringify(finalEnvelope)}\n\nevent: done\ndata: {"run_id":"run_1","chat_id":7}\n\n`,
    ];
    const fetchMock = jest.fn().mockResolvedValue(streamingResponse(chunks));
    global.fetch = fetchMock as typeof fetch;

    const { result } = renderHook(() => useCompleteText());
    await act(async () => {
      await result.current.completeText('Say hello');
    });

    expect(fetchMock).toHaveBeenCalledWith(
      '/agent/complete_text_stream',
      expect.objectContaining({ signal: expect.objectContaining({ aborted: false }) }),
    );
    const requestBody = JSON.parse(fetchMock.mock.calls[0][1]?.body as string);
    expect(requestBody).toMatchObject({
      prompt: 'Say hello',
      enable_tools: true,
    });
    expect(requestBody).not.toHaveProperty('agentic_mode');
    expect(result.current.loading).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.state_chat_id).toBe(7);
    expect(result.current.completedTurn).toMatchObject({
      run_id: 'run_1',
      prompt: 'Say hello',
      message: 'Hello',
      chat_id: 7,
      origin_chat_id: null,
    });
    expect(result.current.completedTurn?.tool_calls).toEqual([toolCall]);
    expect(result.current.completedTurn?.artifacts).toEqual([artifact]);
  });

  it('sends additional instructions without aborting or replacing the active stream', async () => {
    Object.defineProperty(global, 'crypto', { configurable: true, value: { randomUUID: () => 'instruction-1' } });
    let finishRead: (value: { done: boolean; value?: Uint8Array }) => void = () => {};
    let signal: AbortSignal | undefined;
    let reads = 0;
    let rejectInstructions = false;
    global.fetch = jest.fn((url: RequestInfo | URL, options?: RequestInit) => {
      if (String(url).endsWith('/instructions')) return Promise.resolve({
        ok: !rejectInstructions, json: async () => ({ detail: 'Too many queued instructions' }),
      } as Response);
      signal = options?.signal as AbortSignal;
      return Promise.resolve({ ok: true, body: { getReader: () => ({ read: () => {
        reads += 1;
        if (reads === 1) return Promise.resolve({ done: false, value: encode('event: run_started\ndata: {"run_id":"run_live"}\n\n') });
        return new Promise((resolve) => { finishRead = resolve; });
      } }) } } as unknown as Response);
    }) as typeof fetch;
    const { result } = renderHook(() => useCompleteText());
    let completion: Promise<void> = Promise.resolve();
    await act(async () => { completion = result.current.completeText('Build it'); });
    await act(async () => { expect(await result.current.steerRun('Use local transcription')).toBe(true); });
    expect(signal?.aborted).toBe(false);
    expect(result.current.loading).toBe(true);
    expect(global.fetch).toHaveBeenCalledWith('/agent/runs/run_live/instructions', expect.objectContaining({
      method: 'POST', body: JSON.stringify({ instruction_id: 'instruction-1', text: 'Use local transcription' }),
    }));
    expect(global.fetch).toHaveBeenCalledTimes(2);
    expect(result.current.activeTurn?.instructions).toEqual([
      { id: 'instruction-1', text: 'Use local transcription', status: 'queued' },
    ]);
    rejectInstructions = true;
    await act(async () => { expect(await result.current.steerRun('More')).toBe(false); });
    expect(result.current.steeringError).toBe('Too many queued instructions');
    await act(async () => { finishRead({ done: true }); await completion; });
  });

  it('aborts the stream and posts cancellation for a started run', async () => {
    let readCount = 0;
    let streamSignal: AbortSignal | undefined;
    const fetchMock = jest.fn((url: RequestInfo | URL, options?: RequestInit) => {
      if (String(url) === '/agent/runs/run_cancel/cancel') {
        return Promise.resolve({
          ok: true,
          json: async () => ({ cancelled: true }),
        } as Response);
      }

      streamSignal = options?.signal as AbortSignal;
      const response = {
        ok: true,
        body: {
          getReader: () => ({
            read: jest.fn(() => {
              readCount += 1;
              if (readCount === 1) {
                return Promise.resolve({
                  done: false,
                  value: encode('event: run_started\ndata: {"run_id":"run_cancel"}\n\n'),
                });
              }
              return new Promise((_, reject) => {
                streamSignal?.addEventListener('abort', () => {
                  const error = new Error('Aborted');
                  error.name = 'AbortError';
                  reject(error);
                }, { once: true });
              });
            }),
          }),
        },
      } as unknown as Response;
      return Promise.resolve(response);
    });
    global.fetch = fetchMock as typeof fetch;

    const { result } = renderHook(() => useCompleteText());
    let completionPromise: Promise<void> = Promise.resolve();
    act(() => {
      completionPromise = result.current.completeText('Keep working');
    });

    await waitFor(() => {
      expect(result.current.activeTurn?.run_id).toBe('run_cancel');
    });

    await act(async () => {
      await result.current.cancelGeneration();
      await completionPromise!;
    });

    expect(fetchMock).toHaveBeenCalledWith(
      '/agent/runs/run_cancel/cancel',
      expect.objectContaining({ method: 'POST' }),
    );
    expect(result.current.activeTurn?.status).toBe('cancelled');
    expect(result.current.loading).toBe(false);
    expect(result.current.error).toBeNull();
  });

  it('reflects cancellation reported by the server stream', async () => {
    global.fetch = jest.fn().mockResolvedValue(streamingResponse([
      'event: run_started\ndata: {"run_id":"run_server_cancel"}\n\n' +
      'event: cancelled\ndata: {"run_id":"run_server_cancel"}\n\n' +
      'event: done\ndata: {"run_id":"run_server_cancel","chat_id":null}\n\n',
    ])) as typeof fetch;

    const { result } = renderHook(() => useCompleteText());
    await act(async () => {
      await result.current.completeText('Stop on the server');
    });

    expect(result.current.activeTurn?.status).toBe('cancelled');
    expect(result.current.loading).toBe(false);
    expect(result.current.error).toBeNull();
  });

  it('marks an unexpected stream EOF as failed', async () => {
    global.fetch = jest.fn().mockResolvedValue(streamingResponse([
      'event: run_started\ndata: {"run_id":"run_eof"}\n\n' +
      'event: delta\ndata: {"text":"partial"}\n\n',
    ])) as typeof fetch;

    const { result } = renderHook(() => useCompleteText());
    await act(async () => {
      await result.current.completeText('Do not stop early');
    });

    expect(result.current.loading).toBe(false);
    expect(result.current.activeTurn?.status).toBe('failed');
    expect(result.current.error).toBe('Chat stream ended before a final response.');
  });

  it('requires review when a socket closes after an action and never retries it', async () => {
    global.fetch = jest.fn().mockResolvedValue(streamingResponse([
      'event: run_started\ndata: {"run_id":"uncertain","chat_id":2}\n\n' +
      'event: tool_call\ndata: {"id":"one","name":"synthetic.write","status":"running"}\n\n',
    ])) as typeof fetch;
    const { result } = renderHook(() => useCompleteText());
    await act(async () => {
      await result.current.completeText('One controlled action', 2);
    });
    expect(result.current.error).toMatch(/action may already have completed/);
    expect(result.current.loading).toBe(false);
    expect(global.fetch).toHaveBeenCalledTimes(1);
  });

  it('ignores buffered events from a superseded stream', async () => {
    let staleReadCount = 0;
    let resolveStaleRead: ((result: {
      done: boolean;
      value: Uint8Array | undefined;
    }) => void) | undefined;
    const staleResponse = {
      ok: true,
      body: {
        getReader: () => ({
          read: jest.fn(() => {
            staleReadCount += 1;
            if (staleReadCount === 1) {
              return Promise.resolve({
                done: false,
                value: encode('event: delta\ndata: {"text":"stale'),
              });
            }
            if (staleReadCount === 2) {
              return new Promise((resolve) => {
                resolveStaleRead = resolve;
              });
            }
            return Promise.resolve({ done: true, value: undefined });
          }),
        }),
      },
    } as unknown as Response;
    const currentResponse = streamingResponse([
      'event: run_started\ndata: {"run_id":"run_current","chat_id":22}\n\n' +
      'event: final\ndata: {"run_id":"run_current","message":["current"],"chat_id":22}\n\n' +
      'event: done\ndata: {"run_id":"run_current","chat_id":22}\n\n',
    ]);
    global.fetch = jest.fn()
      .mockResolvedValueOnce(staleResponse)
      .mockResolvedValueOnce(currentResponse) as typeof fetch;

    const { result } = renderHook(() => useCompleteText());
    let staleCompletion: Promise<void> = Promise.resolve();
    act(() => {
      staleCompletion = result.current.completeText('old request');
    });
    await waitFor(() => expect(resolveStaleRead).toBeDefined());

    await act(async () => {
      await result.current.completeText('current request');
    });

    await act(async () => {
      resolveStaleRead?.({
        done: false,
        value: encode('"}\n\nevent: final\ndata: {"run_id":"run_stale","message":["stale"],"chat_id":11}\n\n'),
      });
      await staleCompletion;
    });

    expect(result.current.state_chat_id).toBe(22);
    expect(result.current.completedTurn).toMatchObject({
      run_id: 'run_current',
      prompt: 'current request',
      message: 'current',
      chat_id: 22,
    });
    expect(result.current.error).toBeNull();
  });

  it('keeps the run active when the server rejects cancellation', async () => {
    let streamSignal: AbortSignal | undefined;
    let readCount = 0;
    const fetchMock = jest.fn((url: RequestInfo | URL, options?: RequestInit) => {
      if (String(url) === '/agent/runs/run_reject/cancel') {
        return Promise.resolve({
          ok: true,
          json: async () => ({ cancelled: false }),
        } as Response);
      }

      streamSignal = options?.signal as AbortSignal;
      return Promise.resolve({
        ok: true,
        body: {
          getReader: () => ({
            read: jest.fn(() => {
              readCount += 1;
              if (readCount === 1) {
                return Promise.resolve({
                  done: false,
                  value: encode('event: run_started\ndata: {"run_id":"run_reject"}\n\n'),
                });
              }
              return new Promise((_, reject) => {
                streamSignal?.addEventListener('abort', () => {
                  const error = new Error('Aborted');
                  error.name = 'AbortError';
                  reject(error);
                }, { once: true });
              });
            }),
          }),
        },
      } as unknown as Response);
    });
    global.fetch = fetchMock as typeof fetch;

    const { result } = renderHook(() => useCompleteText());
    let completionPromise: Promise<void> = Promise.resolve();
    act(() => {
      completionPromise = result.current.completeText('Keep running');
    });
    await waitFor(() => expect(result.current.activeTurn?.run_id).toBe('run_reject'));

    await act(async () => {
      await result.current.cancelGeneration();
    });

    expect(streamSignal?.aborted).toBe(false);
    expect(result.current.activeTurn?.status).toBe('streaming');
    expect(result.current.error).toBe('The server did not accept the cancellation request.');

    act(() => result.current.resetChatSession());
    await completionPromise;
  });

  it('resets the local session identity for New Chat', async () => {
    global.fetch = jest.fn().mockResolvedValue(streamingResponse([
      'event: run_started\ndata: {"run_id":"run_7","chat_id":null}\n\n' +
      'event: final\ndata: {"run_id":"run_7","message":["done"],"chat_id":7}\n\n' +
      'event: done\ndata: {"run_id":"run_7","chat_id":7}\n\n',
    ])) as typeof fetch;

    const { result } = renderHook(() => useCompleteText());
    await act(async () => {
      await result.current.completeText('First chat');
    });
    expect(result.current.state_chat_id).toBe(7);

    act(() => result.current.resetChatSession());

    expect(result.current.state_chat_id).toBeNull();
    expect(result.current.activeTurn).toBeNull();
    expect(result.current.completedTurn).toBeNull();
  });
});


describe('stream text batching', () => {
  const originalFetch = global.fetch;
  afterEach(() => { global.fetch = originalFetch; jest.restoreAllMocks(); });

  const controlledStream = () => {
    let deliver: (value: { done: boolean; value?: Uint8Array }) => void;
    const read = jest.fn(() => new Promise(resolve => { deliver = resolve; }));
    global.fetch = jest.fn().mockResolvedValue({ ok: true, body: { getReader: () => ({ read }) } });
    return async (chunk?: string) => {
      await act(async () => {
        deliver(chunk === undefined ? { done: true } : { done: false, value: encode(chunk) });
      });
    };
  };

  it('coalesces deltas per frame and flushes partial text before errors', async () => {
    const frames: FrameRequestCallback[] = [];
    jest.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => frames.push(callback));
    const cancel = jest.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {});
    const send = controlledStream();
    const { result } = renderHook(() => useCompleteText());
    let completion: Promise<void>;
    await act(async () => { completion = result.current.completeText('hello'); });
    await send('event: run_started\ndata: {"run_id":"batched"}\n\n');
    await send('event: delta\ndata: {"text":"one"}\n\n');
    await send('event: delta\ndata: {"text":" two"}\n\n');
    expect(result.current.streamingText).toBe('');
    expect(frames).toHaveLength(1);
    act(() => frames[0](0));
    expect(result.current.streamingText).toBe('one two');
    await send('event: delta\ndata: {"text":" three"}\n\n');
    await send('event: error\ndata: {"message":"disconnected"}\n\n');
    expect(result.current.activeTurn?.message).toBe('one two three');
    expect(result.current.error).toBe('disconnected');
    expect(cancel).toHaveBeenCalled();
    await send();
    await act(async () => { await completion; });
  });

  it('discards buffered text on reset and cancels its scheduled frame', async () => {
    let frame: FrameRequestCallback = () => {};
    jest.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => { frame = callback; return 7; });
    const cancel = jest.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {});
    const send = controlledStream();
    const { result, unmount } = renderHook(() => useCompleteText());
    let completion: Promise<void>;
    await act(async () => { completion = result.current.completeText('hello'); });
    await send('event: delta\ndata: {"text":"old chat"}\n\n');
    act(() => result.current.resetChatSession());
    expect(cancel).toHaveBeenCalledWith(7);
    act(() => frame(0));
    expect(result.current.streamingText).toBe('');
    expect(result.current.activeTurn).toBeNull();
    await send();
    await act(async () => { await completion; });
    unmount();
  });
});
