import { act, renderHook, waitFor } from '@testing-library/react';
import useChatCollaboration, { extractApiErrorDetail } from '../useChatCollaboration';
import { ChatArtifactItem } from '../../chatTypes';

class MockEventSource {
  static instances: MockEventSource[] = [];
  url: string;
  closed = false;
  onopen: ((ev: Event) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  private listeners: Record<string, Set<EventListener>> = {};

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: EventListener) {
    if (!this.listeners[type]) {
      this.listeners[type] = new Set();
    }
    this.listeners[type].add(listener);
  }

  removeEventListener(type: string, listener: EventListener) {
    this.listeners[type]?.delete(listener);
  }

  close() {
    this.closed = true;
  }

  emit(type: string, data: Record<string, unknown>) {
    const event = { type, data: JSON.stringify(data) } as MessageEvent;
    this.listeners[type]?.forEach((listener) => listener(event));
  }

  triggerError() {
    this.onerror?.(new Event('error'));
  }
}

const makeJsonResponse = (body: unknown, status = 200): Response => ({
  ok: status >= 200 && status < 300,
  status,
  json: jest.fn(async () => body),
}) as unknown as Response;

const SAMPLE_ARTIFACT: ChatArtifactItem = {
  artifact_id: 'art_1',
  chat_session_id: 42,
  title: 'Spec',
  kind: 'markdown',
  mime_type: 'text/markdown',
  content: '# Spec',
  version: 1,
  created_at: '2026-12-05T12:00:00Z',
  updated_at: '2026-12-05T12:00:00Z',
};

describe('extractApiErrorDetail', () => {
  it('handles string, FastAPI validation array, object message, and fallback', () => {
    expect(extractApiErrorDetail({ detail: 'Forbidden' }, 'fallback')).toBe('Forbidden');
    expect(
      extractApiErrorDetail({ detail: [{ msg: 'Field required' }] }, 'fallback')
    ).toBe('Field required');
    expect(
      extractApiErrorDetail({ detail: { message: 'Version conflict' } }, 'fallback')
    ).toBe('Version conflict');
    expect(extractApiErrorDetail({ detail: {} }, 'fallback')).toBe('fallback');
    expect(extractApiErrorDetail(null, 'fallback')).toBe('fallback');
  });
});

const flushAsyncWork = async () => {
  await act(async () => {
    for (let i = 0; i < 6; i += 1) {
      await Promise.resolve();
    }
  });
};

describe('useChatCollaboration', () => {
  const originalEventSource = (global as unknown as { EventSource?: unknown }).EventSource;
  const originalFetch = global.fetch;

  beforeEach(() => {
    MockEventSource.instances = [];
    (global as unknown as { EventSource: unknown }).EventSource = MockEventSource;
    jest.useRealTimers();
  });

  afterEach(() => {
    (global as unknown as { EventSource?: unknown }).EventSource = originalEventSource;
    global.fetch = originalFetch;
    jest.useRealTimers();
  });

  it('reconnects EventSource with latest after_seq, deduplicates seqs, fires onRemoteTurnCompleted, and sends typing', async () => {
    jest.useFakeTimers();
    const onRemoteTurnCompleted = jest.fn();
    const fetchMock = jest.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/participants')) {
        return makeJsonResponse({ shared: true, participants: [], presence: [], active_run_id: null });
      }
      if (url.endsWith('/artifacts')) {
        return makeJsonResponse({ artifacts: [SAMPLE_ARTIFACT] });
      }
      if (url.endsWith('/presence')) {
        return makeJsonResponse({ ok: true });
      }
      return makeJsonResponse({});
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    const { result } = renderHook(() => useChatCollaboration(42, onRemoteTurnCompleted));

    await flushAsyncWork();
    expect(result.current.artifacts).toHaveLength(1);
    expect(MockEventSource.instances).toHaveLength(1);
    expect(MockEventSource.instances[0].url).toBe('/api/v1/chats/42/events?after_seq=0');

    act(() => {
      MockEventSource.instances[0].emit('turn_completed', {
        seq: 5,
        event: 'turn_completed',
        payload: { run_id: 'run_1' },
      });
    });
    expect(onRemoteTurnCompleted).toHaveBeenCalledTimes(1);

    // Duplicate or older seq must be ignored.
    act(() => {
      MockEventSource.instances[0].emit('turn_completed', {
        seq: 5,
        event: 'turn_completed',
        payload: { run_id: 'run_1' },
      });
    });
    expect(onRemoteTurnCompleted).toHaveBeenCalledTimes(1);

    // Triggering error closes the initial EventSource and reopens with after_seq=5.
    act(() => {
      MockEventSource.instances[0].triggerError();
    });
    expect(MockEventSource.instances[0].closed).toBe(true);

    act(() => {
      jest.advanceTimersByTime(1000);
    });
    expect(MockEventSource.instances).toHaveLength(2);
    expect(MockEventSource.instances[1].url).toBe('/api/v1/chats/42/events?after_seq=5');

    // stream_reset resets cursor to 0 and triggers refresh.
    const participantFetchesBeforeReset = fetchMock.mock.calls.filter(([url]) =>
      String(url).endsWith('/participants')
    ).length;
    act(() => {
      MockEventSource.instances[1].emit('stream_reset', {
        seq: 0,
        event: 'stream_reset',
        payload: { reason: 'stale_cursor' },
      });
    });
    await flushAsyncWork();
    const participantFetchesAfterReset = fetchMock.mock.calls.filter(([url]) =>
      String(url).endsWith('/participants')
    ).length;
    expect(participantFetchesAfterReset).toBe(participantFetchesBeforeReset + 1);

    await act(async () => {
      await result.current.sendTyping(true);
    });
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/chats/42/presence',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ is_typing: true }),
      })
    );
  });

  it('ignores stale refresh responses when switching chats and surfaces HTTP errors', async () => {
    let resolveChat1Part!: (value: Response) => void;
    let resolveChat1Art!: (value: Response) => void;

    const fetchMock = jest.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url === '/api/v1/chats/1/participants') {
        return new Promise<Response>((resolve) => {
          resolveChat1Part = resolve;
        });
      }
      if (url === '/api/v1/chats/1/artifacts') {
        return new Promise<Response>((resolve) => {
          resolveChat1Art = resolve;
        });
      }
      if (url === '/api/v1/chats/2/participants') {
        return Promise.resolve(makeJsonResponse({ detail: 'Access denied' }, 403));
      }
      if (url === '/api/v1/chats/2/artifacts') {
        return Promise.resolve(
          makeJsonResponse({
            artifacts: [{ ...SAMPLE_ARTIFACT, artifact_id: 'art_chat2', chat_session_id: 2, title: 'Chat 2 Spec' }],
          })
        );
      }
      return Promise.resolve(makeJsonResponse({}));
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    const { result, rerender } = renderHook(
      ({ id }: { id: number }) => useChatCollaboration(id),
      { initialProps: { id: 1 } }
    );

    rerender({ id: 2 });

    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    expect(result.current.artifacts[0].artifact_id).toBe('art_chat2');
    expect(result.current.error).toContain('Access denied');

    // Late resolution from chat 1 must not overwrite chat 2 state.
    await act(async () => {
      resolveChat1Part(
        makeJsonResponse({
          shared: true,
          participants: [
            {
              participant_id: 9,
              chat_session_id: 1,
              pitchblend_sub: 'pb_old',
              display_name: 'Old',
              role: 'collaborator',
              added_at: '2026-12-05T12:00:00Z',
            },
          ],
          presence: [],
          active_run_id: null,
        })
      );
      resolveChat1Art(
        makeJsonResponse({
          artifacts: [{ ...SAMPLE_ARTIFACT, artifact_id: 'art_chat1', chat_session_id: 1, title: 'Chat 1 Spec' }],
        })
      );
      await Promise.resolve();
    });

    expect(result.current.artifacts).toHaveLength(1);
    expect(result.current.artifacts[0].artifact_id).toBe('art_chat2');
    expect(result.current.participants).toHaveLength(0);
  });

  it('upserts updated artifacts missing from local state, hydrates metadata-only SSE updates, and throws on search errors', async () => {
    const fetchMock = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === '/api/v1/chats/42/participants') {
        return makeJsonResponse({ shared: true, participants: [], presence: [], active_run_id: null });
      }
      if (url === '/api/v1/chats/42/artifacts') {
        return makeJsonResponse({ artifacts: [] });
      }
      if (url === '/api/v1/chats/42/artifacts/art_missing' && init?.method === 'PATCH') {
        return makeJsonResponse({
          artifact: { ...SAMPLE_ARTIFACT, artifact_id: 'art_missing', version: 2, title: 'Upserted' },
        });
      }
      if (url === '/api/v1/chats/42/artifacts/art_sse') {
        return makeJsonResponse({
          artifact: { ...SAMPLE_ARTIFACT, artifact_id: 'art_sse', version: 3, content: 'Hydrated body' },
        });
      }
      if (url.startsWith('/api/v1/chats/42/artifacts/search')) {
        return makeJsonResponse({ detail: [{ msg: 'Query too short' }] }, 422);
      }
      return makeJsonResponse({});
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    const { result } = renderHook(() => useChatCollaboration(42));
    await waitFor(() => {
      expect(result.current.loading).toBe(false);
    });

    await act(async () => {
      await result.current.updateArtifact('art_missing', { title: 'Upserted', expected_version: 1 });
    });
    expect(result.current.artifacts.map((a) => a.artifact_id)).toContain('art_missing');

    // Metadata-only artifact_updated SSE frame hydrates full content.
    act(() => {
      MockEventSource.instances[0].emit('artifact_updated', {
        seq: 2,
        event: 'artifact_updated',
        payload: {
          action: 'updated',
          artifact: {
            artifact_id: 'art_sse',
            chat_session_id: 42,
            title: 'SSE Artifact',
            kind: 'markdown',
            mime_type: 'text/markdown',
            version: 3,
            created_at: '2026-12-05T12:00:00Z',
            updated_at: '2026-12-05T12:02:00Z',
          },
        },
      });
    });

    await waitFor(() => {
      const hydrated = result.current.artifacts.find((a) => a.artifact_id === 'art_sse');
      expect(hydrated?.content).toBe('Hydrated body');
    });

    await expect(result.current.searchArtifacts('x')).rejects.toThrow('Query too short');
  });
});
