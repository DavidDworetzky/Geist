import { useEffect, useReducer, useRef, useState } from 'react';
import { UserSettings } from './useUserSettings';
import {
  ActiveChatTurn,
  ChatImageRequest,
  ChatTurnResult,
  CompleteTextResponse,
  ModelLoadStatus,
  OrchestrationState,
  PlanTask,
  SkillPin,
  ToolCallResult,
  TurnOptions,
  WorkArtifact,
  UserInstruction,
} from '../chatTypes';


const AGENT_TYPE_MAPPING = {
  "online": "HTTPAGENT",
  "local": "LOCALAGENT",
  "default": "LOCALAGENT"
}

const DEFAULT_AGENT_TYPE = "LOCALAGENT";
const MODEL_STATUS_POLL_DELAYS_MS = [1000, 2000, 5000] as const;

export const getAgentTypeFromSettings = (settings: UserSettings | null): string => {
  if (!settings) {
    return DEFAULT_AGENT_TYPE;
  }
  const agentType = AGENT_TYPE_MAPPING[settings.default_agent_type as keyof typeof AGENT_TYPE_MAPPING] || DEFAULT_AGENT_TYPE;
  return agentType;
};

const getDefaultParams = (settings: UserSettings | null) => ({
  max_tokens: settings?.default_max_tokens ?? 1024,
  n: 1,
  stop: null,
  temperature: settings?.default_temperature ?? 1,
  top_p: settings?.default_top_p ?? 1,
  frequency_penalty: settings?.default_frequency_penalty ?? 0,
  presence_penalty: settings?.default_presence_penalty ?? 0,
  echo: false,
  best_of: 0,
  prompt_tokens: [0],
  response_format: "text",
  agent_type: getAgentTypeFromSettings(settings),
  enable_tools: true,
  agentic_mode: settings ? settings.agentic_mode_enabled !== false : undefined,
});

type ToolCallUpdate = Partial<ToolCallResult> & Pick<ToolCallResult, 'id'>;

export interface ChatStreamState {
  activeTurn: ActiveChatTurn | null;
  completedTurn: ChatTurnResult | null;
  loading: boolean;
  error: string | null;
}

export type ChatStreamAction =
  | { type: 'START'; prompt: string; chatId: number | null; startedAt?: string }
  | { type: 'RUN_STARTED'; runId: string; chatId?: number | null }
  | { type: 'TEXT_DELTA'; text: string }
  | { type: 'MODEL_LOAD_STATUS'; status: ModelLoadStatus }
  | { type: 'TOOL_UPSERT'; toolCall: ToolCallUpdate }
  | { type: 'ARTIFACT_UPSERT'; artifact: WorkArtifact }
  | { type: 'PLAN_UPDATE'; tasks: PlanTask[]; warning?: string | null }
  | { type: 'GOAL_UPDATE'; orchestration: OrchestrationState }
  | { type: 'USER_INSTRUCTION'; instruction: UserInstruction }
  | { type: 'FINAL'; prompt: string; data: CompleteTextResponse }
  | { type: 'DONE'; runId?: string | null; chatId?: number | null }
  | { type: 'ERROR'; message: string; modelLoad?: ModelLoadStatus }
  | { type: 'CANCELLING' }
  | { type: 'CANCEL_FAILED'; message: string }
  | { type: 'CANCELLED'; chatId?: number | null }
  | { type: 'RESET' }
  | { type: 'STREAM_CLOSED' };

export const initialChatStreamState: ChatStreamState = {
  activeTurn: null,
  completedTurn: null,
  loading: false,
  error: null,
};

const normalizeMessage = (message: string | string[] | undefined): string => {
  if (Array.isArray(message)) {
    return message[0] ?? '';
  }
  return message ?? '';
};

const mergeToolCall = (
  current: ToolCallResult | undefined,
  update: ToolCallUpdate,
): ToolCallResult => ({
  id: update.id,
  name: update.name ?? current?.name ?? 'Unknown tool',
  arguments: update.arguments ?? current?.arguments ?? {},
  status: update.status ?? current?.status ?? 'proposed',
  requires_approval: update.requires_approval ?? current?.requires_approval,
  requires_per_call_approval:
    update.requires_per_call_approval ?? current?.requires_per_call_approval,
  can_grant: update.can_grant ?? current?.can_grant,
  result_summary: update.result_summary ?? current?.result_summary,
  preview: update.preview === undefined ? current?.preview : update.preview,
  artifact_ids: update.artifact_ids ?? current?.artifact_ids,
  error: update.error ?? current?.error,
});

const upsertToolCall = (
  toolCalls: ToolCallResult[],
  update: ToolCallUpdate,
): ToolCallResult[] => {
  const existingIndex = toolCalls.findIndex((toolCall) => toolCall.id === update.id);
  if (existingIndex === -1) {
    return [...toolCalls, mergeToolCall(undefined, update)];
  }

  return toolCalls.map((toolCall, index) =>
    index === existingIndex ? mergeToolCall(toolCall, update) : toolCall
  );
};

const upsertArtifact = (
  artifacts: WorkArtifact[],
  artifact: WorkArtifact,
): WorkArtifact[] => {
  const existingIndex = artifacts.findIndex((current) => current.id === artifact.id);
  if (existingIndex === -1) {
    return [...artifacts, artifact];
  }

  return artifacts.map((current, index) =>
    index === existingIndex ? { ...current, ...artifact } : current
  );
};

const dedupeTools = (toolCalls: ToolCallResult[]): ToolCallResult[] =>
  toolCalls.reduce<ToolCallResult[]>(
    (current, toolCall) => upsertToolCall(current, toolCall),
    [],
  );

const dedupeArtifacts = (artifacts: WorkArtifact[]): WorkArtifact[] =>
  artifacts.reduce<WorkArtifact[]>(
    (current, artifact) => upsertArtifact(current, artifact),
    [],
  );

const isStatusCurrentForTurn = (
  status: ModelLoadStatus,
  turnStartedAt: string,
): boolean => {
  const statusUpdatedAt = Date.parse(status.updated_at);
  const startedAt = Date.parse(turnStartedAt);
  return !Number.isFinite(statusUpdatedAt)
    || !Number.isFinite(startedAt)
    || statusUpdatedAt >= startedAt;
};

export const chatStreamReducer = (
  state: ChatStreamState,
  action: ChatStreamAction,
): ChatStreamState => {
  switch (action.type) {
    case 'START':
      return {
        activeTurn: {
          run_id: null,
          prompt: action.prompt,
          message: '',
          chat_id: action.chatId,
          origin_chat_id: action.chatId,
          status: 'connecting',
          started_at: action.startedAt ?? new Date().toISOString(),
          tool_calls: [],
          artifacts: [],
        },
        completedTurn: null,
        loading: true,
        error: null,
      };
    case 'RUN_STARTED':
      if (!state.activeTurn) return state;
      return {
        ...state,
        activeTurn: {
          ...state.activeTurn,
          run_id: action.runId,
          chat_id: action.chatId ?? state.activeTurn.chat_id,
          status: 'streaming',
          model_load: state.activeTurn.model_load
            ? {
                ...state.activeTurn.model_load,
                state: 'ready',
                detail: 'Model is loaded and ready.',
              }
            : undefined,
        },
      };
    case 'MODEL_LOAD_STATUS':
      if (!state.activeTurn || state.activeTurn.run_id) return state;
      if (!isStatusCurrentForTurn(action.status, state.activeTurn.started_at)) return state;
      return {
        ...state,
        error: action.status.state === 'failed' ? action.status.detail : state.error,
        activeTurn: {
          ...state.activeTurn,
          model_load: action.status,
          status: action.status.state === 'failed'
            ? 'failed'
            : action.status.state === 'ready' || action.status.state === 'unloaded'
              ? 'connecting'
              : 'model_loading',
        },
      };
    case 'TEXT_DELTA':
      if (!state.activeTurn) return state;
      return {
        ...state,
        activeTurn: {
          ...state.activeTurn,
          message: state.activeTurn.message + action.text,
          status: 'streaming',
        },
      };
    case 'TOOL_UPSERT': {
      if (!state.activeTurn) return state;
      const toolCalls = upsertToolCall(state.activeTurn.tool_calls, action.toolCall);
      const awaitingApproval = toolCalls.some(
        (toolCall) => toolCall.status === 'awaiting_approval'
      );
      return {
        ...state,
        activeTurn: {
          ...state.activeTurn,
          tool_calls: toolCalls,
          status: awaitingApproval ? 'awaiting_approval' : 'streaming',
        },
      };
    }
    case 'USER_INSTRUCTION': {
      if (!state.activeTurn) return state;
      const existing = state.activeTurn.instructions ?? [];
      if (action.instruction.status === 'queued'
        && existing.some(item => item.id === action.instruction.id && item.status === 'applied')) return state;
      return {
        ...state,
        activeTurn: {
          ...state.activeTurn,
          instructions: [...existing.filter(item => item.id !== action.instruction.id), action.instruction],
        },
      };
    }
    case 'ARTIFACT_UPSERT':
      if (!state.activeTurn) return state;
      return {
        ...state,
        activeTurn: {
          ...state.activeTurn,
          artifacts: upsertArtifact(state.activeTurn.artifacts, action.artifact),
        },
      };
    case 'PLAN_UPDATE':
      if (!state.activeTurn) return state;
      return {
        ...state,
        activeTurn: {
          ...state.activeTurn,
          orchestration: {
            ...(state.activeTurn.orchestration ?? { agentic_mode: true }),
            agentic_mode: true,
            tasks: action.tasks,
            decomposition_warning: action.warning ?? null,
          },
        },
      };
    case 'GOAL_UPDATE':
      if (!state.activeTurn) return state;
      return {
        ...state,
        activeTurn: {
          ...state.activeTurn,
          orchestration: {
            ...(state.activeTurn.orchestration ?? { agentic_mode: true, tasks: [] }),
            ...action.orchestration,
          },
        },
      };
    case 'FINAL': {
      const completedTurn: ChatTurnResult = {
        image_ids: action.data.image_ids,
        run_id: action.data.run_id ?? state.activeTurn?.run_id ?? null,
        prompt: state.activeTurn?.prompt ?? action.prompt,
        message: normalizeMessage(action.data.message),
        chat_id: action.data.chat_id,
        origin_chat_id: state.activeTurn?.origin_chat_id ?? null,
        tool_calls: dedupeTools(action.data.tool_calls ?? []),
        artifacts: dedupeArtifacts(action.data.artifacts ?? []),
        orchestration: action.data.orchestration ?? state.activeTurn?.orchestration ?? null,
        instructions: action.data.instructions ?? state.activeTurn?.instructions ?? [],
      };
      return {
        ...state,
        activeTurn: null,
        completedTurn,
        error: null,
      };
    }
    case 'DONE':
      return {
        ...state,
        loading: false,
        activeTurn: state.activeTurn
          ? {
              ...state.activeTurn,
              run_id: action.runId ?? state.activeTurn.run_id,
              chat_id: action.chatId ?? state.activeTurn.chat_id,
            }
          : null,
      };
    case 'ERROR':
      return {
        ...state,
        loading: false,
        error: action.modelLoad ? null : action.message,
        activeTurn: state.activeTurn
          ? { ...state.activeTurn, status: 'failed', model_load: action.modelLoad }
          : null,
      };
    case 'CANCELLING':
      return {
        ...state,
        error: null,
        activeTurn: state.activeTurn
          ? { ...state.activeTurn, status: 'cancelling' }
          : null,
      };
    case 'CANCEL_FAILED':
      return {
        ...state,
        error: action.message,
        activeTurn: state.activeTurn
          ? { ...state.activeTurn, status: 'streaming' }
          : null,
      };
    case 'CANCELLED':
      return {
        ...state,
        loading: false,
        error: null,
        activeTurn: state.activeTurn
          ? {
              ...state.activeTurn,
              chat_id: action.chatId ?? state.activeTurn.chat_id,
              status: 'cancelled',
              model_load: undefined,
              tool_calls: state.activeTurn.tool_calls.map<ToolCallResult>((toolCall) =>
                ['proposed', 'awaiting_approval', 'running'].includes(toolCall.status)
                  ? { ...toolCall, status: 'cancelled' }
                  : toolCall
              ),
            }
          : null,
      };
    case 'RESET':
      return initialChatStreamState;
    case 'STREAM_CLOSED':
      return { ...state, loading: false };
    default:
      return state;
  }
};

interface ParsedSseEvent {
  event: string;
  data: unknown;
}

export const parseSseEventBlock = (eventBlock: string): ParsedSseEvent | null => {
  const lines = eventBlock.replace(/\r\n/g, '\n').split('\n');
  const eventName = lines
    .find((line) => line.startsWith('event:'))
    ?.slice('event:'.length)
    .trim();
  const dataLines = lines
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.slice('data:'.length).trimStart());

  if (!eventName || dataLines.length === 0) {
    return null;
  }

  const serializedData = dataLines.join('\n');
  try {
    return { event: eventName, data: JSON.parse(serializedData) };
  } catch {
    return { event: eventName, data: serializedData };
  }
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null;

const useCompleteText = (userSettings: UserSettings | null = null) => {
  const [streamState, dispatch] = useReducer(chatStreamReducer, initialChatStreamState);
  const [state_chat_id, setStateChatId] = useState<number | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const activeRunIdRef = useRef<string | null>(null);
  const [steeringError, setSteeringError] = useState<string | null>(null);
  const [steeringStatus, setSteeringStatus] = useState<string | null>(null);
  const [isSteering, setIsSteering] = useState(false);
  const instructionSequenceRef = useRef(0);
  const pendingTextRef = useRef('');
  const textFrameRef = useRef<number | null>(null);

  const clearPendingText = () => {
    if (textFrameRef.current !== null) window.cancelAnimationFrame(textFrameRef.current);
    textFrameRef.current = null;
    pendingTextRef.current = '';
  };
  const flushPendingText = () => {
    const text = pendingTextRef.current;
    clearPendingText();
    if (text) dispatch({ type: 'TEXT_DELTA', text });
  };
  const queueText = (text: string) => {
    pendingTextRef.current += text;
    if (textFrameRef.current === null) {
      textFrameRef.current = window.requestAnimationFrame(flushPendingText);
    }
  };

  useEffect(() => () => {
    clearPendingText();
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
  }, []);

  const hasActiveTurn = streamState.activeTurn !== null;
  const activeRunId = streamState.activeTurn?.run_id;
  const currentModelState = streamState.activeTurn?.model_load?.state;
  const activeTurnStartedAt = streamState.activeTurn?.started_at;
  const modelStatusIsTerminal = currentModelState === 'ready' || currentModelState === 'failed';
  const shouldPollModelStatus = Boolean(
    streamState.loading
    && hasActiveTurn
    && !activeRunId
    && userSettings?.default_agent_type === 'local'
    && userSettings?.default_local_model
    && !modelStatusIsTerminal
  );

  useEffect(() => {
    const modelId = userSettings?.default_local_model;
    if (!shouldPollModelStatus || !modelId || !activeTurnStartedAt) return undefined;

    let stopped = false;
    let pollTimer: number | undefined;
    let consecutiveFailures = 0;

    const poll = async () => {
      let keepPolling = true;
      let nextDelay: number = MODEL_STATUS_POLL_DELAYS_MS[0];
      try {
        const response = await fetch(
          `/api/v1/models/status/${encodeURIComponent(modelId)}`,
          { headers: { 'Content-Type': 'application/json' } },
        );
        if (response.ok) {
          const status = await response.json() as ModelLoadStatus;
          if (!stopped) dispatch({ type: 'MODEL_LOAD_STATUS', status });
          const currentForTurn = isStatusCurrentForTurn(status, activeTurnStartedAt);
          keepPolling = !currentForTurn
            || (status.state !== 'ready' && status.state !== 'failed');
          consecutiveFailures = 0;
        } else if (response.status === 404) {
          keepPolling = false;
        } else {
          nextDelay = MODEL_STATUS_POLL_DELAYS_MS[
            Math.min(consecutiveFailures, MODEL_STATUS_POLL_DELAYS_MS.length - 1)
          ];
          consecutiveFailures += 1;
        }
      } catch {
        // The chat stream remains authoritative. A transient polling failure
        // should not replace its eventual response or error.
        nextDelay = MODEL_STATUS_POLL_DELAYS_MS[
          Math.min(consecutiveFailures, MODEL_STATUS_POLL_DELAYS_MS.length - 1)
        ];
        consecutiveFailures += 1;
      }
      if (!stopped && keepPolling) {
        pollTimer = window.setTimeout(poll, nextDelay);
      }
    };

    void poll();
    return () => {
      stopped = true;
      if (pollTimer !== undefined) window.clearTimeout(pollTimer);
    };
  }, [
    shouldPollModelStatus,
    activeTurnStartedAt,
    userSettings?.default_local_model,
  ]);

  const handleSseEvent = (
    eventBlock: string,
    turnPrompt: string,
    onFinal?: (response: CompleteTextResponse) => void,
  ): string | null => {
    const parsedEvent = parseSseEventBlock(eventBlock);
    if (!parsedEvent) return null;

    const { event, data } = parsedEvent;
    if (event !== 'delta') flushPendingText();
    if (event === 'run_started' && isRecord(data) && typeof data.run_id === 'string') {
      const chatId = typeof data.chat_id === 'number' ? data.chat_id : null;
      activeRunIdRef.current = data.run_id;
      if (chatId !== null) setStateChatId(chatId);
      dispatch({ type: 'RUN_STARTED', runId: data.run_id, chatId });
    } else if (event === 'delta' && isRecord(data)) {
      queueText(typeof data.text === 'string' ? data.text : '');
    } else if (event === 'tool_call' && isRecord(data) && typeof data.id === 'string') {
      dispatch({ type: 'TOOL_UPSERT', toolCall: data as unknown as ToolCallUpdate });
    } else if (event === 'artifact' && isRecord(data) && typeof data.id === 'string') {
      dispatch({ type: 'ARTIFACT_UPSERT', artifact: data as unknown as WorkArtifact });
    } else if (event === 'plan' && isRecord(data) && Array.isArray(data.tasks)) {
      dispatch({
        type: 'PLAN_UPDATE',
        tasks: data.tasks as PlanTask[],
        warning: typeof data.warning === 'string' ? data.warning : null,
      });
    } else if (event === 'goal' && isRecord(data) && Array.isArray(data.tasks)) {
      dispatch({ type: 'GOAL_UPDATE', orchestration: data as unknown as OrchestrationState });
    } else if (event === 'user_instruction' && isRecord(data) && typeof data.id === 'string' && typeof data.text === 'string') {
      dispatch({ type: 'USER_INSTRUCTION', instruction: data as unknown as UserInstruction });
    } else if (event === 'final' && isRecord(data)) {
      const response = data as unknown as CompleteTextResponse;
      onFinal?.(response);
      if (typeof response.run_id === 'string') {
        activeRunIdRef.current = response.run_id;
      }
      if (typeof response.chat_id === 'number') {
        setStateChatId(response.chat_id);
      }
      dispatch({ type: 'FINAL', prompt: turnPrompt, data: response });
    } else if (event === 'done' && isRecord(data)) {
      const runId = typeof data.run_id === 'string' ? data.run_id : activeRunIdRef.current;
      const chatId = typeof data.chat_id === 'number' ? data.chat_id : null;
      if (chatId !== null) setStateChatId(chatId);
      dispatch({ type: 'DONE', runId, chatId });
      activeRunIdRef.current = null;
    } else if (event === 'error') {
      const chatId = isRecord(data) && typeof data.chat_id === 'number'
        ? data.chat_id
        : null;
      if (chatId !== null) setStateChatId(chatId);
      const message = isRecord(data)
        ? String(data.message ?? data.error ?? 'Chat stream failed')
        : String(data || 'Chat stream failed');
      const failure = isRecord(data) && isRecord(data.model_load) ? data.model_load : null;
      const modelLoad: ModelLoadStatus | undefined = failure
        && failure.state === 'failed'
        && typeof failure.model_id === 'string'
        && typeof failure.detail === 'string'
        && typeof failure.updated_at === 'string'
        && (failure.error_code === 'gpu_memory' || failure.error_code === 'system_memory'
          || failure.error_code === 'unified_memory')
        ? {
            model_id: failure.model_id, state: 'failed', detail: failure.detail,
            error_code: failure.error_code, started_at: null, updated_at: failure.updated_at,
            can_offload_to_system_ram: failure.can_offload_to_system_ram === true,
          }
        : undefined;
      dispatch({ type: 'ERROR', message, modelLoad });
    } else if (event === 'cancelled') {
      const chatId = isRecord(data) && typeof data.chat_id === 'number'
        ? data.chat_id
        : null;
      if (chatId !== null) setStateChatId(chatId);
      dispatch({ type: 'CANCELLED', chatId });
      activeRunIdRef.current = null;
    }
    return event;
  };

  const completeText = async (
    inputText: string,
    chat_id?: number | null,
    memorySettings?: {
      memory_enabled: boolean;
      memory_mode: 'public' | 'private';
      folder_id: number | null;
    },
    execution?: {
      attachments?: ChatImageRequest;
      skills?: SkillPin[];
      runOptions?: TurnOptions;
      signal?: AbortSignal;
      agenticMode?: boolean;
      sideContext?: {
        context: Array<{ user: string; ai: string }>;
        local_only: boolean;
        source_chat_id?: number;
      };
      onFinal?: (response: CompleteTextResponse) => void;
      onRejected?: () => void;
    },
  ) => {
    if (execution?.signal?.aborted) return;
    clearPendingText();
    abortControllerRef.current?.abort();
    const abortController = new AbortController();
    abortControllerRef.current = abortController;
    const abortFromCaller = () => abortController.abort();
    execution?.signal?.addEventListener('abort', abortFromCaller, { once: true });
    activeRunIdRef.current = null;

    const currentChatId = chat_id === undefined ? state_chat_id : chat_id;
    setSteeringError(null);
    setSteeringStatus(null);
    const prompt = inputText;
    const params = getDefaultParams(userSettings);
    dispatch({ type: 'START', prompt, chatId: currentChatId });
    let terminalEventSeen = false;
    let observedAction = false;
    const interrupted = 'An action may already have completed. Check the outcome in Session tools before continuing.';
    const consume = (block: string) => {
      const handledEvent = handleSseEvent(block, prompt, execution?.onFinal);
      if (handledEvent === 'tool_call' || handledEvent === 'artifact') observedAction = true;
      if (handledEvent && ['final', 'error', 'cancelled'].includes(handledEvent)) terminalEventSeen = true;
    };
    const ownsStream = () => (
      abortControllerRef.current === abortController && !abortController.signal.aborted
    );

    try {
      const sideContext = execution?.sideContext;
      const endpoint = sideContext
        ? '/agent/side_conversation'
        : currentChatId !== null
          ? `/agent/complete_text_stream/${currentChatId}`
          : '/agent/complete_text_stream';

      const response = await fetch(endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(sideContext ? { prompt, ...sideContext } : {
          prompt,
          ...params,
          ...memorySettings,
          ...execution?.attachments,
          ...(execution?.skills?.length ? {
            skills: execution.skills.map(({ skill_id, revision }) => ({ skill_id, revision })),
          } : {}),
          ...(execution?.runOptions ? { run_options: execution.runOptions } : {}),
          ...(execution?.agenticMode === undefined ? {} : { agentic_mode: execution.agenticMode }),
        }),
        signal: abortController.signal,
      });

      if (!ownsStream()) return;

      if (!response.ok) {
        if (execution?.attachments || execution?.skills?.length || execution?.runOptions) {
          const failure = await response.json().catch(() => null);
          if (!ownsStream()) return;
          // Only a pre-stream client rejection can safely return an unsent draft.
          // A network failure or a stream error may follow a completed action.
          if (!sideContext && response.status >= 400 && response.status < 500) {
            execution.onRejected?.();
          }
          throw new Error(typeof failure?.detail === 'string'
            ? failure.detail
            : execution?.attachments
              ? 'Could not send screenshots. Check the images and your selected vision model.'
              : 'Could not start this request. Check the selected skills and run options.');
        }
        throw new Error('Failed to complete text');
      }

      if (!response.body) {
        const data: CompleteTextResponse = await response.json();
        if (!ownsStream()) return;
        if (typeof data.run_id === 'string') activeRunIdRef.current = data.run_id;
        if (typeof data.chat_id === 'number') setStateChatId(data.chat_id);
        dispatch({ type: 'FINAL', prompt, data });
        dispatch({ type: 'DONE', runId: data.run_id, chatId: data.chat_id });
        terminalEventSeen = true;
        execution?.onFinal?.(data);
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        if (!ownsStream()) return;
        const { value, done } = await reader.read();
        if (!ownsStream()) return;
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split(/\r?\n\r?\n/);
        buffer = events.pop() ?? '';

        for (const eventBlock of events) {
          if (!ownsStream()) return;
          consume(eventBlock);
        }
      }

      if (!ownsStream()) return;
      buffer += decoder.decode();
      if (buffer.trim()) {
        if (!ownsStream()) return;
        consume(buffer);
      }
      flushPendingText();
      if (!terminalEventSeen && ownsStream()) {
        dispatch({
          type: 'ERROR',
          message: observedAction ? interrupted : 'Chat stream ended before a final response.',
        });
      }
    } catch (err) {
      if (abortControllerRef.current !== abortController || terminalEventSeen) {
        return;
      }
      flushPendingText();
      if ((err as { name?: string })?.name === 'AbortError') {
        dispatch({ type: 'CANCELLED' });
      } else {
        dispatch({
          type: 'ERROR',
          message: observedAction ? interrupted : err instanceof Error ? err.message : 'An unknown error occurred',
        });
      }
    } finally {
      execution?.signal?.removeEventListener('abort', abortFromCaller);
      if (abortControllerRef.current === abortController) {
        abortControllerRef.current = null;
        dispatch({ type: 'STREAM_CLOSED' });
      }
    }
  };

  const steerRun = async (text: string): Promise<boolean> => {
    const runId = activeRunIdRef.current;
    if (!runId || !streamState.loading) return false;
    setIsSteering(true);
    setSteeringError(null);
    setSteeringStatus(null);
    const instructionId = globalThis.crypto?.randomUUID?.() ?? `${runId}:${Date.now()}:${++instructionSequenceRef.current}`;
    try {
      const response = await fetch(`/agent/runs/${encodeURIComponent(runId)}/instructions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ instruction_id: instructionId, text }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        const detail = typeof body?.detail === 'string' ? body.detail
          : Array.isArray(body?.detail) ? body.detail.map((item: { msg?: string }) => item.msg).filter(Boolean).join('; ')
            : 'Instructions were not accepted. Keep your message and retry.';
        throw new Error(detail);
      }
      if (activeRunIdRef.current === runId) {
        dispatch({ type: 'USER_INSTRUCTION', instruction: { id: instructionId, text: text.trim(), status: 'queued' } });
      }
      setSteeringStatus('Instructions queued. The agent will read them before its next step.');
      return true;
    } catch (error) {
      setSteeringError(error instanceof Error ? error.message : 'Could not send instructions.');
      return false;
    } finally {
      setIsSteering(false);
    }
  };

  const cancelGeneration = async () => {
    flushPendingText();
    const runId = activeRunIdRef.current;
    if (!runId) {
      abortControllerRef.current?.abort();
      dispatch({ type: 'CANCELLED' });
      return;
    }

    dispatch({ type: 'CANCELLING' });

    try {
      const response = await fetch(`/agent/runs/${encodeURIComponent(runId)}/cancel`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      });
      const result = await response.json() as { cancelled?: boolean };
      if (activeRunIdRef.current !== runId) {
        return;
      }
      if (!response.ok || result.cancelled !== true) {
        dispatch({
          type: 'CANCEL_FAILED',
          message: 'The server did not accept the cancellation request.',
        });
        return;
      }
      flushPendingText();
      activeRunIdRef.current = null;
      abortControllerRef.current?.abort();
      dispatch({ type: 'CANCELLED' });
    } catch (error) {
      console.warn(`Failed to cancel run ${runId}`, error);
      if (activeRunIdRef.current !== runId) {
        return;
      }
      dispatch({
        type: 'CANCEL_FAILED',
        message: 'Could not reach the server to cancel this run.',
      });
    }
  };

  const resetChatSession = () => {
    clearPendingText();
    const runId = activeRunIdRef.current;
    if (runId) {
      void fetch(`/agent/runs/${encodeURIComponent(runId)}/cancel`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      }).catch((error) => console.warn(`Failed to cancel run ${runId}`, error));
    }
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    activeRunIdRef.current = null;
    setStateChatId(null);
    dispatch({ type: 'RESET' });
  };

  const prompt = streamState.activeTurn?.prompt ?? streamState.completedTurn?.prompt ?? null;
  const streamingText = streamState.activeTurn?.message ?? '';
  const completedText = streamState.completedTurn?.message ?? null;

  return {
    prompt,
    completeText,
    steerRun,
    steeringError,
    steeringStatus,
    isSteering,
    cancelGeneration,
    resetChatSession,
    loading: streamState.loading,
    error: streamState.error,
    completedText,
    completedTurn: streamState.completedTurn,
    activeTurn: streamState.activeTurn,
    streamingText,
    state_chat_id,
  };
};

export default useCompleteText;
