import { useState, useRef, useCallback, useEffect } from 'react';
import { LiveVoiceSession } from '../Utils/liveVoiceSession';
import { LocalVoiceSession } from '../Utils/localVoiceSession';
import { DictationSession } from '../Utils/dictationSession';
import {
  CONVERSATION_PROVIDERS,
  PipelineToolEvent,
  PipelineVoiceSession,
} from '../Utils/pipelineVoiceSession';
import { ToolCallResult } from '../chatTypes';
import { ChatMemorySettings } from './useChatMemory';

interface UseVoiceChatProps {
  sessionId: number;
  mode?: 'dictation' | 'live';
  agentType?: string;
  sttProvider?: string;
  sttModel?: string;
  sttLanguage?: string;
  bargeInEnabled?: boolean;
  ttsProvider?: string;
  ttsModel?: string;
  ttsVoice?: string;
  ttsLanguage?: string;
  memorySettings?: Pick<ChatMemorySettings, 'memory_enabled' | 'memory_mode' | 'folder_id'>;
  onLiveStart?: () => void;
  onLiveDelegate?: (transcript: string, signal: AbortSignal) => Promise<string>;
  onTranscriptFinal?: (text: string) => void;
  onError?: (error: string) => void;
}

export interface PipelineToolState {
  runId: string | null;
  toolCalls: ToolCallResult[];
}

type VoiceSession = LiveVoiceSession | LocalVoiceSession | DictationSession | PipelineVoiceSession;

const LISTENING = 'Live · Listening';

function upsertToolCall(list: ToolCallResult[], incoming: ToolCallResult): ToolCallResult[] {
  const index = list.findIndex(item => item.id === incoming.id);
  if (index === -1) return [...list, incoming];
  const next = [...list];
  next[index] = { ...next[index], ...incoming };
  return next;
}

const useVoiceChat = (props: UseVoiceChatProps) => {
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [status, setStatus] = useState('');
  const [partialTranscript, setPartialTranscript] = useState('');
  const [assistantText, setAssistantText] = useState('');
  const [audioLevel, setAudioLevel] = useState(0);
  const [pipelineTools, setPipelineTools] = useState<PipelineToolState>({ runId: null, toolCalls: [] });
  const sessionRef = useRef<VoiceSession | null>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  const handlePipelineToolEvent = useCallback((event: PipelineToolEvent) => {
    setPipelineTools(current => {
      if (event.type === 'run_started') {
        return { runId: event.runId ?? null, toolCalls: [] };
      }
      if (event.type === 'cancelled') {
        return { runId: event.runId ?? current.runId, toolCalls: [] };
      }
      if (event.toolCall) {
        return {
          runId: event.runId ?? current.runId,
          toolCalls: upsertToolCall(current.toolCalls, event.toolCall),
        };
      }
      return current;
    });
  }, []);

  const startRecording = useCallback(async () => {
    if (sessionRef.current) return;
    const current = propsRef.current;
    if (current.mode === 'live') current.onLiveStart?.();
    setIsRecording(true);
    setIsProcessing(true);
    setStatus('Connecting…');
    setPartialTranscript('');
    setAssistantText('');
    setPipelineTools({ runId: null, toolCalls: [] });
    let session: VoiceSession;
    const onClosed = () => {
      sessionRef.current = null;
      setIsRecording(false);
      setIsProcessing(false);
      setAudioLevel(0);
      setStatus('');
      setPipelineTools({ runId: null, toolCalls: [] });
    };
    const onError = (error: string) => propsRef.current.onError?.(error);
    const onReady = () => { setIsProcessing(false); setStatus(LISTENING); };
    if (current.mode === 'live' && current.ttsProvider && !CONVERSATION_PROVIDERS.has(current.ttsProvider)) {
      session = new PipelineVoiceSession({
        sessionId: current.sessionId,
        agentType: current.agentType,
        sttProvider: current.sttProvider,
        sttModel: current.sttModel,
        sttLanguage: current.sttLanguage,
        bargeInEnabled: current.bargeInEnabled,
        enableTools: true,
        ttsProvider: current.ttsProvider,
        ttsModel: current.ttsModel,
        ttsVoice: current.ttsVoice,
        ttsLanguage: current.ttsLanguage,
        memoryEnabled: current.memorySettings?.memory_enabled,
        memoryMode: current.memorySettings?.memory_mode,
        folderId: current.memorySettings?.folder_id,
        onReady,
        onUserText: setPartialTranscript,
        onAssistantText: setAssistantText,
        onProcessing: processing => {
          setIsProcessing(processing);
          setStatus(processing ? 'Thinking…' : LISTENING);
        },
        onToolEvent: handlePipelineToolEvent,
        onError,
        onClosed,
      });
    } else if (current.mode === 'live') {
      const LiveSession = current.ttsProvider === 'local_live' ? LocalVoiceSession : LiveVoiceSession;
      session = new LiveSession({
        model: current.ttsModel,
        voice: current.ttsVoice,
        onDelegate: current.onLiveDelegate
          ? (transcript, signal) => propsRef.current.onLiveDelegate!(transcript, signal)
          : undefined,
        onReady,
        onTranscript: (role, text) => {
          if (role === 'user') setPartialTranscript(previous => (previous + text).slice(-4000));
          else setAssistantText(previous => (previous + text).slice(-4000));
        },
        onAudioLevel: setAudioLevel,
        onError,
        onClosed,
      });
    } else {
      session = new DictationSession({
        provider: current.sttProvider || 'mms',
        sttModel: current.sttModel,
        sttLanguage: current.sttLanguage,
        onReady: () => { setIsProcessing(false); setStatus('Dictating…'); },
        onProcessing: () => { setIsRecording(false); setIsProcessing(true); setStatus('Transcribing…'); },
        onText: text => propsRef.current.onTranscriptFinal?.(text),
        onError,
        onClosed,
      });
    }
    sessionRef.current = session;
    await session.start();
  }, [handlePipelineToolEvent]);

  const stopRecording = useCallback(() => {
    const session = sessionRef.current;
    if (session instanceof DictationSession) session.stop();
    else if (session) { setStatus('Ending call…'); session.close(); }
  }, []);

  const toggleRecording = useCallback(() => {
    if (sessionRef.current) stopRecording();
    else void startRecording();
  }, [startRecording, stopRecording]);

  const delegateLocalLive = useCallback(async (promptOverride?: string) => {
    const session = sessionRef.current;
    if (session instanceof LocalVoiceSession) {
      return session.delegateLatest(promptOverride);
    }
    return null;
  }, []);

  useEffect(() => () => sessionRef.current?.dispose(), []);
  useEffect(() => {
    sessionRef.current?.dispose();
    setPartialTranscript('');
    setAssistantText('');
    setPipelineTools({ runId: null, toolCalls: [] });
  }, [props.sessionId]);

  return {
    isRecording,
    isProcessing,
    status,
    partialTranscript,
    assistantText,
    audioLevel,
    pipelineTools,
    delegateLocalLive,
    startRecording,
    stopRecording,
    toggleRecording,
  };
};

export default useVoiceChat;
