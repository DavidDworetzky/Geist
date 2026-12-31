import {
  BARGE_IN_CONSECUTIVE_FRAMES,
  PipelineToolEvent,
  PipelineVoiceSession,
} from '../pipelineVoiceSession';

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = WebSocket.OPEN;
  binaryType = 'blob';
  sent: Array<string | ArrayBuffer> = [];
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;

  constructor(public url: string) {
    FakeSocket.instances.push(this);
  }

  send(data: string | ArrayBuffer) {
    this.sent.push(data);
  }

  close() {
    this.readyState = WebSocket.CLOSED;
  }
}

function makeAudioHarness() {
  let audioCallback: ((event: any) => void) | null = null;
  const stoppedSources: number[] = [];
  let sourceCount = 0;

  class FakeAudioContext {
    sampleRate = 16000;
    currentTime = 0;
    destination = {};
    resume = jest.fn().mockResolvedValue(undefined);
    close = jest.fn().mockResolvedValue(undefined);
    createMediaStreamSource = jest.fn(() => ({ connect: jest.fn() }));
    createScriptProcessor = jest.fn(() => ({
      set onaudioprocess(fn: ((event: any) => void) | null) {
        audioCallback = fn;
      },
      connect: jest.fn(),
      disconnect: jest.fn(),
    }));
    createBuffer = jest.fn((_ch: number, len: number, sr: number) => ({
      duration: len / sr,
      getChannelData: () => new Float32Array(len),
    }));
    createBufferSource = jest.fn(() => {
      const id = ++sourceCount;
      return {
        buffer: null,
        onended: null,
        connect: jest.fn(),
        disconnect: jest.fn(),
        start: jest.fn(),
        stop: jest.fn(() => stoppedSources.push(id)),
      };
    });
  }

  return {
    FakeAudioContext,
    triggerMicFrame(amplitude: number) {
      const samples = new Float32Array(1024).fill(amplitude);
      audioCallback?.({ inputBuffer: { getChannelData: () => samples } });
    },
    stoppedSources,
  };
}

describe('PipelineVoiceSession barge-in, i18n, and tool events', () => {
  const originalWebSocket = global.WebSocket;
  const originalAudioContext = window.AudioContext;
  const originalMediaDevices = navigator.mediaDevices;

  beforeEach(() => {
    FakeSocket.instances = [];
    (global as any).WebSocket = FakeSocket;
    (global as any).WebSocket.OPEN = 1;
    (global as any).WebSocket.CLOSED = 3;
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: jest.fn().mockResolvedValue({
          getTracks: () => [{ stop: jest.fn() }],
        }),
      },
    });
  });

  afterEach(() => {
    (global as any).WebSocket = originalWebSocket;
    window.AudioContext = originalAudioContext;
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: originalMediaDevices,
    });
  });

  it('keeps strict half-duplex gating when bargeInEnabled is false', async () => {
    const harness = makeAudioHarness();
    window.AudioContext = harness.FakeAudioContext as any;

    const session = new PipelineVoiceSession({
      sessionId: 42,
      sttProvider: 'local_whisper',
      sttModel: 'openai/whisper-large-v3-turbo',
      sttLanguage: 'es',
      bargeInEnabled: false,
      ttsProvider: 'kokoro',
      onReady: jest.fn(),
      onUserText: jest.fn(),
      onAssistantText: jest.fn(),
      onProcessing: jest.fn(),
      onError: jest.fn(),
      onClosed: jest.fn(),
    });

    await session.start();
    const socket = FakeSocket.instances[0];
    expect(socket.url).toContain('stt_provider=local_whisper');
    expect(socket.url).toContain('stt_model=openai%2Fwhisper-large-v3-turbo');
    expect(socket.url).toContain('stt_language=es');
    expect(socket.url).toContain('enable_tools=true');

    await socket.onmessage?.({ data: JSON.stringify({ type: 'ready' }) });
    await socket.onmessage?.({ data: JSON.stringify({ type: 'audio_start', encoding: 'pcm_s16le', sample_rate: 24000, channels: 1 }) });
    await socket.onmessage?.({ data: new Int16Array(128).buffer });

    for (let i = 0; i < BARGE_IN_CONSECUTIVE_FRAMES + 2; i += 1) {
      harness.triggerMicFrame(0.3);
    }

    expect(socket.sent).toEqual([]);
    expect(harness.stoppedSources).toEqual([]);
    session.dispose();
  });

  it('triggers barge-in after sustained speech, stops playback, sends barge_in, and flushes pre-roll PCM', async () => {
    const harness = makeAudioHarness();
    window.AudioContext = harness.FakeAudioContext as any;
    const toolEvents: PipelineToolEvent[] = [];

    const session = new PipelineVoiceSession({
      sessionId: 7,
      bargeInEnabled: true,
      ttsProvider: 'kokoro',
      onReady: jest.fn(),
      onUserText: jest.fn(),
      onAssistantText: jest.fn(),
      onProcessing: jest.fn(),
      onToolEvent: event => toolEvents.push(event),
      onError: jest.fn(),
      onClosed: jest.fn(),
    });

    await session.start();
    const socket = FakeSocket.instances[0];
    await socket.onmessage?.({ data: JSON.stringify({ type: 'ready' }) });
    await socket.onmessage?.({ data: JSON.stringify({ type: 'run_started', run_id: 'run-9' }) });
    await socket.onmessage?.({
      data: JSON.stringify({
        type: 'tool_approval_required',
        run_id: 'run-9',
        tool_call: { id: 'call-1', name: 'send_email', status: 'awaiting_approval' },
      }),
    });
    expect(toolEvents).toHaveLength(2);
    expect(toolEvents[1].type).toBe('tool_approval_required');

    // Start assistant playback
    await socket.onmessage?.({ data: JSON.stringify({ type: 'audio_start', encoding: 'pcm_s16le', sample_rate: 24000, channels: 1 }) });
    await socket.onmessage?.({ data: new Int16Array(128).buffer });

    // Single transient click does NOT trigger barge-in
    harness.triggerMicFrame(0.2);
    harness.triggerMicFrame(0.0);
    expect(socket.sent).toEqual([]);

    // Sustained speech triggers barge-in on the Nth consecutive frame
    for (let i = 0; i < BARGE_IN_CONSECUTIVE_FRAMES; i += 1) {
      harness.triggerMicFrame(0.25);
    }

    expect(harness.stoppedSources).toHaveLength(1);
    expect(socket.sent[0]).toBe(JSON.stringify({ type: 'barge_in' }));
    // All N pre-roll onset PCM frames were flushed right after barge_in
    const pcmFrames = socket.sent.slice(1).filter(item => item instanceof ArrayBuffer);
    expect(pcmFrames).toHaveLength(BARGE_IN_CONSECUTIVE_FRAMES);

    session.dispose();
  });
});
