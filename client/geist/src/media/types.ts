import type { Selection } from '../VideoLoras';

export type MediaKind = 'image' | 'video';

export type MediaRecipe = {
  loras?: Selection[] | null;
  model: string;
  prompt: string;
  negative_prompt?: string;
  size: string;
  seconds?: number;
  sampler: string;
  scheduler?: string;
  flow_shift?: number;
  steps: number;
  guidance?: number;
  seed: number | null;
};

export type MediaProfile = {
  id: string;
  kind: MediaKind;
  title: string;
  installed: boolean;
  supported: boolean;
  sizes: string[];
  defaults: Omit<MediaRecipe, 'model' | 'prompt'>;
  missing: number;
  bytes: number;
  components: string[];
  installing?: boolean;
  received?: number;
  error?: string;
};

export type MediaJob = {
  id: string;
  kind: MediaKind;
  model: string;
  status: string;
  chat_id: number;
  error?: string;
  bytes: number;
  created: string;
  recipe?: MediaRecipe | null;
  private_loras?: boolean;
  lora_names?: Record<string, string>;
};

export type MediaDefaults = {
  image_model?: string | null;
  video_model?: string | null;
};

const PENDING_STATUSES = ['queued', 'waiting_for_device', 'loading', 'generating', 'encoding'];

export const isMediaJobPending = (job: MediaJob): boolean => PENDING_STATUSES.includes(job.status);

export const hasPendingMediaJobs = (jobs: MediaJob[]): boolean =>
  Array.isArray(jobs) && jobs.some(isMediaJobPending);

export const isAnyModelInstalling = (profiles: MediaProfile[]): boolean =>
  Array.isArray(profiles) && profiles.some((profile) => profile.installing);

export const formatGigabytes = (bytes: number): string => (bytes / 1e9).toFixed(2) + ' GB';

export function toRecipePayload(recipe: MediaRecipe): MediaRecipe {
  const {
    model,
    prompt,
    negative_prompt,
    size,
    seconds,
    steps,
    guidance,
    seed,
    sampler,
    scheduler,
    flow_shift,
    loras,
  } = recipe;
  return {
    model,
    prompt,
    negative_prompt,
    size,
    seconds,
    steps,
    guidance,
    seed,
    sampler,
    scheduler,
    flow_shift,
    loras,
  };
}
