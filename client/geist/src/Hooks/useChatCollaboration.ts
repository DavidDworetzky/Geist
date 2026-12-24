import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ChatArtifactItem,
  ChatArtifactSearchMatch,
  ChatParticipant,
  ChatPresenceMember,
} from '../chatTypes';

export interface TypingUser {
  sub: string;
  display_name: string;
  role: string;
}

export interface ShareInviteResult {
  participant: ChatParticipant;
  share_token: string;
  auth_scheme: string;
}

export interface UseChatCollaborationResult {
  shared: boolean;
  participants: ChatParticipant[];
  presence: ChatPresenceMember[];
  typingUsers: TypingUser[];
  activeRunId: string | null;
  artifacts: ChatArtifactItem[];
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  inviteParticipant: (pitchblendSub: string, displayName: string) => Promise<ShareInviteResult>;
  revokeParticipant: (pitchblendSub: string) => Promise<void>;
  sendTyping: (isTyping: boolean) => Promise<void>;
  createArtifact: (input: { title: string; content: string; kind?: string }) => Promise<ChatArtifactItem>;
  updateArtifact: (
    artifactId: string,
    input: { title?: string; content?: string; kind?: string; expected_version?: number }
  ) => Promise<ChatArtifactItem>;
  deleteArtifact: (artifactId: string) => Promise<void>;
  searchArtifacts: (query: string) => Promise<ChatArtifactSearchMatch[]>;
}

export function extractApiErrorDetail(body: unknown, fallback: string): string {
  if (!body || typeof body !== 'object') {
    return fallback;
  }
  const detail = (body as { detail?: unknown }).detail;
  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (typeof first === 'string' && first.trim()) {
      return first;
    }
    if (
      first &&
      typeof first === 'object' &&
      typeof (first as { msg?: unknown }).msg === 'string' &&
      (first as { msg: string }).msg.trim()
    ) {
      return (first as { msg: string }).msg;
    }
  }
  if (
    detail &&
    typeof detail === 'object' &&
    typeof (detail as { message?: unknown }).message === 'string' &&
    (detail as { message: string }).message.trim()
  ) {
    return (detail as { message: string }).message;
  }
  return fallback;
}

function upsertArtifactItem(
  items: ChatArtifactItem[],
  incoming: ChatArtifactItem
): ChatArtifactItem[] {
  const exists = items.some((item) => item.artifact_id === incoming.artifact_id);
  if (!exists) {
    return [incoming, ...items];
  }
  return items.map((item) =>
    item.artifact_id === incoming.artifact_id ? incoming : item
  );
}

export default function useChatCollaboration(
  chatId: string | number | null | undefined,
  onRemoteTurnCompleted?: () => void
): UseChatCollaborationResult {
  const numericChatId =
    chatId !== null && chatId !== undefined && `${chatId}`.trim() !== ''
      ? Number(chatId)
      : null;
  const validChatId =
    numericChatId !== null && Number.isFinite(numericChatId) && numericChatId > 0
      ? numericChatId
      : null;

  const [shared, setShared] = useState(false);
  const [participants, setParticipants] = useState<ChatParticipant[]>([]);
  const [presence, setPresence] = useState<ChatPresenceMember[]>([]);
  const [typingUsers, setTypingUsers] = useState<TypingUser[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [artifacts, setArtifacts] = useState<ChatArtifactItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const lastSeqRef = useRef(0);
  const currentChatIdRef = useRef<number | null>(validChatId);
  currentChatIdRef.current = validChatId;
  const refreshRequestIdRef = useRef(0);
  const refreshAbortRef = useRef<AbortController | null>(null);
  const artifactMutationGenRef = useRef(0);
  const deletedArtifactIdsRef = useRef<Set<string>>(new Set());
  const onRemoteTurnCompletedRef = useRef(onRemoteTurnCompleted);
  onRemoteTurnCompletedRef.current = onRemoteTurnCompleted;

  const refresh = useCallback(async () => {
    refreshAbortRef.current?.abort();
    const requestId = refreshRequestIdRef.current + 1;
    refreshRequestIdRef.current = requestId;

    if (validChatId === null) {
      refreshAbortRef.current = null;
      setShared(false);
      setParticipants([]);
      setPresence([]);
      setTypingUsers([]);
      setActiveRunId(null);
      setArtifacts([]);
      setLoading(false);
      setError(null);
      return;
    }

    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    refreshAbortRef.current = controller;
    const startedArtifactGen = artifactMutationGenRef.current;
    const targetChatId = validChatId;

    setLoading(true);
    setError(null);
    try {
      const fetchInit = controller ? { signal: controller.signal } : undefined;
      const [partRes, artRes] = await Promise.all([
        fetch(`/api/v1/chats/${targetChatId}/participants`, fetchInit),
        fetch(`/api/v1/chats/${targetChatId}/artifacts`, fetchInit),
      ]);
      if (
        requestId !== refreshRequestIdRef.current ||
        currentChatIdRef.current !== targetChatId
      ) {
        return;
      }

      const loadErrors: string[] = [];
      if (partRes.ok) {
        const partJson = await partRes.json();
        if (
          requestId !== refreshRequestIdRef.current ||
          currentChatIdRef.current !== targetChatId
        ) {
          return;
        }
        setShared(Boolean(partJson.shared));
        setParticipants(Array.isArray(partJson.participants) ? partJson.participants : []);
        setPresence(Array.isArray(partJson.presence) ? partJson.presence : []);
        setActiveRunId(partJson.active_run_id ?? null);
      } else {
        const partErrBody = await partRes.json().catch(() => ({}));
        loadErrors.push(
          extractApiErrorDetail(partErrBody, `Failed to load participants (${partRes.status})`)
        );
      }

      if (artRes.ok) {
        const artJson = await artRes.json();
        if (
          requestId !== refreshRequestIdRef.current ||
          currentChatIdRef.current !== targetChatId
        ) {
          return;
        }
        const fetchedArtifacts: ChatArtifactItem[] = Array.isArray(artJson.artifacts)
          ? artJson.artifacts
          : [];
        if (artifactMutationGenRef.current === startedArtifactGen) {
          deletedArtifactIdsRef.current.clear();
          setArtifacts(fetchedArtifacts);
        } else {
          setArtifacts((prev) => {
            const byId = new Map<string, ChatArtifactItem>();
            prev.forEach((item) => {
              if (!deletedArtifactIdsRef.current.has(item.artifact_id)) {
                byId.set(item.artifact_id, item);
              }
            });
            const merged: ChatArtifactItem[] = [];
            const seen = new Set<string>();
            fetchedArtifacts.forEach((fetched) => {
              if (deletedArtifactIdsRef.current.has(fetched.artifact_id)) {
                return;
              }
              seen.add(fetched.artifact_id);
              const existing = byId.get(fetched.artifact_id);
              if (existing && existing.version >= fetched.version) {
                merged.push(existing);
              } else {
                merged.push(fetched);
              }
            });
            prev.forEach((item) => {
              if (
                !seen.has(item.artifact_id) &&
                !deletedArtifactIdsRef.current.has(item.artifact_id)
              ) {
                merged.unshift(item);
              }
            });
            return merged;
          });
        }
      } else {
        const artErrBody = await artRes.json().catch(() => ({}));
        loadErrors.push(
          extractApiErrorDetail(artErrBody, `Failed to load artifacts (${artRes.status})`)
        );
      }

      if (
        requestId === refreshRequestIdRef.current &&
        currentChatIdRef.current === targetChatId
      ) {
        setError(loadErrors.length > 0 ? loadErrors.join('; ') : null);
      }
    } catch (err) {
      if (
        (err instanceof Error && err.name === 'AbortError') ||
        requestId !== refreshRequestIdRef.current ||
        currentChatIdRef.current !== targetChatId
      ) {
        return;
      }
      setError(err instanceof Error ? err.message : 'Failed to load collaboration state');
    } finally {
      if (
        requestId === refreshRequestIdRef.current &&
        currentChatIdRef.current === targetChatId
      ) {
        setLoading(false);
      }
    }
  }, [validChatId]);

  useEffect(() => {
    lastSeqRef.current = 0;
    artifactMutationGenRef.current = 0;
    deletedArtifactIdsRef.current.clear();
    setShared(false);
    setParticipants([]);
    setPresence([]);
    setTypingUsers([]);
    setActiveRunId(null);
    setArtifacts([]);
    setError(null);
    void refresh();

    return () => {
      refreshAbortRef.current?.abort();
    };
  }, [validChatId, refresh]);

  useEffect(() => {
    if (validChatId === null || typeof EventSource === 'undefined') {
      return;
    }
    const targetChatId = validChatId;
    let disposed = false;
    let source: EventSource | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let reconnectAttempt = 0;

    const eventNames = [
      'presence',
      'typing',
      'turn_started',
      'turn_completed',
      'turn_failed',
      'turn_cancelled',
      'participant_changed',
      'artifact_updated',
      'stream_reset',
    ];

    const hydrateArtifact = async (artifactId: string) => {
      try {
        const res = await fetch(
          `/api/v1/chats/${targetChatId}/artifacts/${encodeURIComponent(artifactId)}`
        );
        if (!res.ok || disposed || currentChatIdRef.current !== targetChatId) {
          return;
        }
        const data = await res.json();
        const full: ChatArtifactItem | undefined = data?.artifact;
        if (!full || typeof full.artifact_id !== 'string') {
          return;
        }
        if (disposed || currentChatIdRef.current !== targetChatId) {
          return;
        }
        artifactMutationGenRef.current += 1;
        deletedArtifactIdsRef.current.delete(full.artifact_id);
        setArtifacts((prev) => {
          const existing = prev.find((item) => item.artifact_id === full.artifact_id);
          if (existing && existing.version > full.version) {
            return prev;
          }
          return upsertArtifactItem(prev, full);
        });
      } catch {
        // Ignore transient hydration failures; Refresh can re-sync.
      }
    };

    const handleCollabMessage = (rawEvent: MessageEvent) => {
      try {
        const parsed = JSON.parse(rawEvent.data);
        const eventName = parsed.event ?? rawEvent.type;
        if (eventName === 'stream_reset') {
          lastSeqRef.current = 0;
          void refresh();
          return;
        }
        if (typeof parsed.seq === 'number') {
          if (parsed.seq <= lastSeqRef.current) {
            return;
          }
          lastSeqRef.current = parsed.seq;
        }
        const payload = parsed.payload ?? {};
        switch (eventName) {
          case 'presence':
            if (Array.isArray(payload.participants)) {
              setPresence(payload.participants);
            }
            break;
          case 'typing':
            if (Array.isArray(payload.typing_users)) {
              setTypingUsers(payload.typing_users);
            }
            break;
          case 'turn_started':
            if (typeof payload.run_id === 'string') {
              setActiveRunId(payload.run_id);
            }
            break;
          case 'turn_completed':
          case 'turn_failed':
          case 'turn_cancelled':
            setActiveRunId(null);
            onRemoteTurnCompletedRef.current?.();
            break;
          case 'participant_changed':
            void refresh();
            break;
          case 'artifact_updated':
            if (payload.action === 'deleted' && typeof payload.artifact_id === 'string') {
              artifactMutationGenRef.current += 1;
              deletedArtifactIdsRef.current.add(payload.artifact_id);
              setArtifacts((prev) =>
                prev.filter((item) => item.artifact_id !== payload.artifact_id)
              );
            } else if (payload.artifact && typeof payload.artifact.artifact_id === 'string') {
              artifactMutationGenRef.current += 1;
              deletedArtifactIdsRef.current.delete(payload.artifact.artifact_id);
              const rawArtifact = payload.artifact as Partial<ChatArtifactItem> & {
                artifact_id: string;
              };
              const hasContent = typeof rawArtifact.content === 'string';
              setArtifacts((prev) => {
                const existing = prev.find(
                  (item) => item.artifact_id === rawArtifact.artifact_id
                );
                const merged: ChatArtifactItem = {
                  ...(existing ?? {
                    artifact_id: rawArtifact.artifact_id,
                    chat_session_id: targetChatId,
                    title: '',
                    kind: 'markdown',
                    mime_type: 'text/markdown',
                    content: '',
                    version: 1,
                    created_at: '',
                    updated_at: '',
                  }),
                  ...rawArtifact,
                  content: hasContent ? (rawArtifact.content as string) : (existing?.content ?? ''),
                };
                return upsertArtifactItem(prev, merged);
              });
              if (!hasContent) {
                void hydrateArtifact(rawArtifact.artifact_id);
              }
            }
            break;
          default:
            break;
        }
      } catch {
        // Ignore malformed keep-alive frames.
      }
    };

    const cleanupSource = (target: EventSource | null) => {
      if (!target) return;
      eventNames.forEach((name) =>
        target.removeEventListener(name, handleCollabMessage as EventListener)
      );
      target.onopen = null;
      target.onerror = null;
      target.close();
    };

    const connect = () => {
      if (disposed) return;
      const nextSource = new EventSource(
        `/api/v1/chats/${targetChatId}/events?after_seq=${lastSeqRef.current}`
      );
      source = nextSource;

      nextSource.onopen = () => {
        reconnectAttempt = 0;
      };
      eventNames.forEach((name) =>
        nextSource.addEventListener(name, handleCollabMessage as EventListener)
      );
      nextSource.onerror = () => {
        if (disposed || source !== nextSource) return;
        cleanupSource(nextSource);
        source = null;
        const delayMs = Math.min(1000 * Math.pow(2, reconnectAttempt), 15000);
        reconnectAttempt += 1;
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null;
          connect();
        }, delayMs);
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      cleanupSource(source);
      source = null;
    };
  }, [validChatId, refresh]);

  const inviteParticipant = useCallback(
    async (pitchblendSub: string, displayName: string): Promise<ShareInviteResult> => {
      if (validChatId === null) {
        throw new Error('Start or select a chat before sharing');
      }
      const res = await fetch(`/api/v1/chats/${validChatId}/participants`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pitchblend_sub: pitchblendSub.trim(),
          display_name: displayName.trim(),
          role: 'collaborator',
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(extractApiErrorDetail(body, 'Failed to share chat'));
      }
      const data: ShareInviteResult = await res.json();
      await refresh();
      return data;
    },
    [validChatId, refresh]
  );

  const revokeParticipant = useCallback(
    async (pitchblendSub: string): Promise<void> => {
      if (validChatId === null) return;
      const res = await fetch(
        `/api/v1/chats/${validChatId}/participants/${encodeURIComponent(pitchblendSub)}`,
        { method: 'DELETE' }
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(extractApiErrorDetail(body, 'Failed to revoke participant'));
      }
      await refresh();
    },
    [validChatId, refresh]
  );

  const sendTyping = useCallback(
    async (isTyping: boolean): Promise<void> => {
      if (validChatId === null) return;
      try {
        await fetch(`/api/v1/chats/${validChatId}/presence`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ is_typing: isTyping }),
        });
      } catch {
        // Presence updates are best-effort.
      }
    },
    [validChatId]
  );

  const createArtifact = useCallback(
    async (input: { title: string; content: string; kind?: string }): Promise<ChatArtifactItem> => {
      if (validChatId === null) {
        throw new Error('Start or select a chat before creating artifacts');
      }
      const res = await fetch(`/api/v1/chats/${validChatId}/artifacts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(input),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(extractApiErrorDetail(body, 'Failed to create artifact'));
      }
      const data = await res.json();
      const created: ChatArtifactItem = data.artifact;
      artifactMutationGenRef.current += 1;
      deletedArtifactIdsRef.current.delete(created.artifact_id);
      setArtifacts((prev) => upsertArtifactItem(prev, created));
      return created;
    },
    [validChatId]
  );

  const updateArtifact = useCallback(
    async (
      artifactId: string,
      input: { title?: string; content?: string; kind?: string; expected_version?: number }
    ): Promise<ChatArtifactItem> => {
      if (validChatId === null) {
        throw new Error('No active chat');
      }
      const res = await fetch(
        `/api/v1/chats/${validChatId}/artifacts/${encodeURIComponent(artifactId)}`,
        {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(input),
        }
      );
      if (res.status === 409) {
        const body = await res.json().catch(() => ({}));
        throw new Error(
          extractApiErrorDetail(
            body,
            'Artifact was updated by another participant. Reload to see the latest version.'
          )
        );
      }
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(extractApiErrorDetail(body, 'Failed to update artifact'));
      }
      const data = await res.json();
      const updated: ChatArtifactItem = data.artifact;
      artifactMutationGenRef.current += 1;
      deletedArtifactIdsRef.current.delete(updated.artifact_id);
      setArtifacts((prev) => upsertArtifactItem(prev, updated));
      return updated;
    },
    [validChatId]
  );

  const deleteArtifact = useCallback(
    async (artifactId: string): Promise<void> => {
      if (validChatId === null) return;
      const res = await fetch(
        `/api/v1/chats/${validChatId}/artifacts/${encodeURIComponent(artifactId)}`,
        { method: 'DELETE' }
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(extractApiErrorDetail(body, 'Failed to delete artifact'));
      }
      artifactMutationGenRef.current += 1;
      deletedArtifactIdsRef.current.add(artifactId);
      setArtifacts((prev) => prev.filter((item) => item.artifact_id !== artifactId));
    },
    [validChatId]
  );

  const searchArtifacts = useCallback(
    async (query: string): Promise<ChatArtifactSearchMatch[]> => {
      if (validChatId === null) return [];
      const res = await fetch(
        `/api/v1/chats/${validChatId}/artifacts/search?q=${encodeURIComponent(query)}`
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(extractApiErrorDetail(body, 'Failed to search artifacts'));
      }
      const data = await res.json();
      return Array.isArray(data.matches) ? data.matches : [];
    },
    [validChatId]
  );

  return {
    shared,
    participants,
    presence,
    typingUsers,
    activeRunId,
    artifacts,
    loading,
    error,
    refresh,
    inviteParticipant,
    revokeParticipant,
    sendTyping,
    createArtifact,
    updateArtifact,
    deleteArtifact,
    searchArtifacts,
  };
}
