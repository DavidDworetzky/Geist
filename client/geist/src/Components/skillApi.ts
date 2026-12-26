import type { SkillPin } from '../chatTypes';

export interface SkillSummary {
  skill_id: string;
  name: string;
  enabled: boolean;
  pinned?: boolean;
  archived?: boolean;
  current_revision: number;
  origin: 'chat' | 'manual' | 'import';
  created_at: string;
}

export interface SkillRevision {
  revision: number;
  instructions: string;
  origin: SkillSummary['origin'] | 'edit' | 'rollback' | 'curation';
  restored_from: number | null;
  has_source: boolean;
  created_at: string;
}

export interface SkillDetail extends SkillSummary {
  revisions: SkillRevision[];
}

export interface SkillDraft {
  instructions: string;
  source: { chat_id: number; turn_ids: string[]; source_ids: string[] };
  omitted: number;
}

export interface SelectedSkill extends SkillPin {
  name: string;
}

export interface SkillText {
  name: string;
  instructions: string;
}

export interface SkillBundle {
  format: 'geist-skills-v1';
  skills: SkillText[];
}

export const originLabel = {
  manual: 'Written here',
  chat: 'From chat',
  import: 'Imported',
  edit: 'Edited',
  rollback: 'Restored',
  curation: 'Approved correction',
};

export function pin({ skill_id, revision }: SkillPin): SkillPin {
  return { skill_id, revision };
}

export async function skillRequest<T>(
  path: string,
  method: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE' = 'GET',
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch('/api/v1/skills/' + path, {
    method, signal,
    ...(body === undefined ? {} : {
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    const failure = await response.json().catch(() => null);
    throw new Error(typeof failure?.detail === 'string' ? failure.detail : 'Could not access the skill library.');
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}

export function readBundle(text: string): SkillBundle {
  let value;
  try {
    value = JSON.parse(text);
  } catch {
    throw new Error('Select a valid JSON file.');
  }
  if (value?.format !== 'geist-skills-v1' || Object.keys(value).length !== 2
    || !Array.isArray(value.skills) || !value.skills.length || value.skills.length > 8
    || !value.skills.every((item: unknown) => {
      if (!item || typeof item !== 'object' || Object.keys(item).length !== 2) return false;
      const { name, instructions } = item as SkillText;
      return typeof name === 'string' && name.trim() && name.length <= 80
        && typeof instructions === 'string' && instructions.trim() && instructions.length <= 12000;
    })
  ) {
    throw new Error('Choose a skill file with one to eight entries containing only a name and instructions.');
  }
  return value;
}

export function downloadBundle(bundle: SkillBundle) {
  const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'geist-skills.json';
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
