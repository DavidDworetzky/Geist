import { submitVoiceToolApproval } from '../useLiveTools';
import { LocalVoiceSession } from '../../Utils/localVoiceSession';

describe('Voice tool approvals and local live delegation', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('submits explicit on-screen tool approval decisions to /agent/runs/{runId}/tool_approval', async () => {
    const fetchMock = jest.fn().mockResolvedValue({ ok: true, status: 200 });
    global.fetch = fetchMock as any;

    await submitVoiceToolApproval('run_123', 'call_456', 'approve');

    expect(fetchMock).toHaveBeenCalledWith('/agent/runs/run_123/tool_approval', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ call_id: 'call_456', decision: 'approve' }),
    });
  });

  it('delegates local live voice transcript and aborts on close', async () => {
    let observedSignal: AbortSignal | null = null;
    const onDelegate = jest.fn(async (_transcript: string, signal: AbortSignal) => {
      observedSignal = signal;
      return 'Done';
    });

    const session = new LocalVoiceSession({
      onReady: jest.fn(),
      onTranscript: jest.fn(),
      onAudioLevel: jest.fn(),
      onDelegate,
      onError: jest.fn(),
      onClosed: jest.fn(),
    });

    const result = await session.delegateLatest('user: check my calendar');
    expect(result).toBe('Done');
    expect(onDelegate).toHaveBeenCalledWith('user: check my calendar', expect.any(AbortSignal));
    expect(observedSignal!.aborted).toBe(false);

    session.close();
    expect(observedSignal!.aborted).toBe(true);
  });
});
