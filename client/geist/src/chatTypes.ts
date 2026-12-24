export type ToolCallStatus =
  | 'proposed'
  | 'awaiting_approval'
  | 'running'
  | 'succeeded'
  | 'failed'
  | 'cancelled';

export interface HistoryReference {
  version?: 'semantic-v1';
  number: number;
  chat_id: number;
  source_id: string;
}

export interface ToolCallPreview {
  loras?: { name: string; weight: number }[];
  sources?: HistoryReference[];
  path?: string | null;
  diff?: string;
  diff_truncated?: boolean;
  before_sha256?: string | null;
  after_sha256?: string | null;
  existed_before?: boolean;
  revertible?: boolean;
  error?: string;
}

export interface ToolCallResult {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  status: ToolCallStatus;
  requires_approval?: boolean;
  requires_per_call_approval?: boolean;
  can_grant?: boolean;
  result_summary?: string;
  artifact_ids?: string[];
  error?: string;
  preview?: ToolCallPreview | null;
  blocked_content_id?: string;
}

export interface WorkArtifact {
  id: string;
  kind: string;
  mime_type: string;
  filename?: string;
  sha256: string;
  data_base64?: string;
  url?: string;
}

export type PlanTaskStatus =
  | 'pending'
  | 'in_progress'
  | 'completed'
  | 'blocked'
  | 'skipped';

export type GoalStatus =
  | 'active'
  | 'waiting_for_user'
  | 'complete'
  | 'paused'
  | 'budget_limited'
  | 'failed';

export interface PlanTask {
  id: string;
  title: string;
  acceptance_criteria: string[];
  status: PlanTaskStatus;
  evidence?: string | null;
  evidence_refs?: string[];
  skip_reason?: string | null;
}

export interface OrchestrationState {
  objective?: string;
  agentic_mode: boolean;
  goal_id?: string | null;
  goal_status?: GoalStatus | null;
  turns_used?: number;
  max_turns?: number;
  tasks: PlanTask[];
  completion_summary?: string | null;
  completion_evidence?: string[];
  decomposition_warning?: string | null;
  waiting_question?: string | null;
  instructions?: Array<{ id: string; text: string; status: string }>;
}

export interface GenerationStats {
  backend: string;
  model_id: string | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  cached_prompt_tokens?: number | null;
  prompt_seconds?: number | null;
  generation_seconds?: number | null;
  total_seconds?: number | null;
  time_to_first_token?: number | null;
  prompt_tps?: number | null;
  generation_tps?: number | null;
  completion_tps?: number | null;
  peak_memory_gb?: number | null;
}

export interface CompleteTextResponse {
  instructions?: UserInstruction[];
  message: string | string[];
  chat_id: number | null;
  run_id?: string | null;
  tool_calls?: ToolCallResult[];
  artifacts?: WorkArtifact[];
  orchestration?: OrchestrationState | null;
  generation_stats?: GenerationStats[];
}

export interface ChatTurnResult {
  instructions?: UserInstruction[];
  run_id: string | null;
  prompt: string;
  message: string;
  chat_id: number | null;
  origin_chat_id: number | null;
  tool_calls: ToolCallResult[];
  artifacts: WorkArtifact[];
  orchestration?: OrchestrationState | null;
  generation_stats?: GenerationStats[];
}

export type ModelLoadState = 'unloaded' | 'loading' | 'ready' | 'failed';

export interface ModelLoadStatus {
  model_id: string;
  state: ModelLoadState;
  detail: string;
  started_at: string | null;
  updated_at: string;
  error_code?: 'gpu_memory' | 'system_memory' | 'unified_memory' | null;
  can_offload_to_system_ram?: boolean;
}

export type ActiveTurnStatus =
  | 'connecting'
  | 'model_loading'
  | 'cancelling'
  | 'streaming'
  | 'awaiting_approval'
  | 'completed'
  | 'failed'
  | 'cancelled';

export interface ActiveChatTurn extends ChatTurnResult {
  status: ActiveTurnStatus;
  started_at: string;
  model_load?: ModelLoadStatus;
}

export interface ChatPair {
  turn_id?: string;
  instructions?: UserInstruction[];
  run_id?: string | null;
  user: string;
  ai: string;
  status?: ActiveTurnStatus;
  model_load?: ModelLoadStatus;
  tool_calls?: ToolCallResult[];
  artifacts?: WorkArtifact[];
  orchestration?: OrchestrationState | null;
  generation_stats?: GenerationStats[];
}

export interface ChatHistory {
  chatHistory: ChatPair[];
}

export interface UserInstruction {
  id: string;
  text: string;
  status: string;
}

export type ToolApprovalDecision = 'approve' | 'session' | 'always' | 'deny';
