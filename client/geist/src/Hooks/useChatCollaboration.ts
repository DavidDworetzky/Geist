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

export default function useChatCollaboration(
  chatId: string | number | null | undefined,
  onRemoteTurnCompleted?: () => void
): UseChatCollaborationResult {
  const numericChatId = chatId !== null && chatId !== undefined && `${chatId}`.trim() !== ''
    ? Number(chatId)
    : null;
  const validChatId = numericChatId !== null && Number.isFinite(numericChatId) && numericChatId > 0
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
  const onRemoteTurnCompletedRef = useRef(onRemoteTurnCompleted);
  onRemoteTurnCompletedRef.current = onRemoteTurnCompleted;

  const refresh = useCallback(async () => {
    if (validChatId === null) {
      setShared(false);
      setParticipants([]);
      setPresence([]);
      setTypingUsers([]);
      setActiveRunId(null);
      setArtifacts([]);
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const [partRes, artRes] = await Promise.all([
        fetch(`/api/v1/chats/${validChatId}/participants`),
        fetch(`/api/v1/chats/${validChatId}/artifacts`),
      ]);
      if (partRes.ok) {
        const partJson = await partRes.json();
        setShared(Boolean(partJson.shared));
        setParticipants(Array.isArray(partJson.participants) ? partJson.participants : []);
        setPresence(Array.isArray(partJson.presence) ? partJson.presence : []);
        setActiveRunId(partJson.active_run_id ?? null);
      }
      if (artRes.ok) {
        const artJson = await artRes.json();
        setArtifacts(Array.isArray(artJson.artifacts) ? artJson.artifacts : []);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load collaboration state');
    } finally {
      setLoading(false);
    }
  }, [validChatId]);

  useEffect(() => {
    lastSeqRef.current = 0;
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (validChatId === null || typeof EventSource === 'undefined') {
      return;
    }
    const source = new EventSource(
      `/api/v1/chats/${validChatId}/events?after_seq=${lastSeqRef.current}`
    );

    const handleCollabMessage = (rawEvent: MessageEvent) => {
      try {
        const parsed = JSON.parse(rawEvent.data);
        if (typeof parsed.seq === 'number' && parsed.seq > lastSeqRef.current) {
          lastSeqRef.current = parsed.seq;
        }
        const payload = parsed.payload ?? {};
        switch (parsed.event) {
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
              setArtifacts((prev) =>
                prev.filter((item) => item.artifact_id !== payload.artifact_id)
              );
            } else if (payload.artifact && typeof payload.artifact.artifact_id === 'string') {
              const incoming: ChatArtifactItem = payload.artifact;
              setArtifacts((prev) => {
                const exists = prev.some((item) => item.artifact_id === incoming.artifact_id);
                if (!exists) return [incoming, ...prev];
                return prev.map((item) =>
                  item.artifact_id === incoming.artifact_id ? incoming : item
                );
              });
            }
            break;
          default:
            break;
        }
      } catch {
        // Ignore malformed keep-alive frames.
      }
    };

    const eventNames = [
      'presence',
      'typing',
      'turn_started',
      'turn_completed',
      'turn_failed',
      'turn_cancelled',
      'participant_changed',
      'artifact_updated',
    ];
    eventNames.forEach((name) => source.addEventListener(name, handleCollabMessage as EventListener));

    return () => {
      eventNames.forEach((name) =>
        source.removeEventListener(name, handleCollabMessage as EventListener)
      );
      source.close();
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
        throw new Error(body.detail || 'Failed to share chat');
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
        throw new Error(body.detail || 'Failed to revoke participant');
      }
      await refresh();
    },
    [validChatId, refresh]
  );

  const sendTyping = useCallback(
    async (isTyping: boolean): Promise<void> => {
      if (validChatId === null) return;
      await fetch(`/api/v1/chats/${validChatId}/presence`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ is_typing: isTyping }),
      }).catch(() => undefined);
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
        throw new Error(body.detail || 'Failed to create artifact');
      }
      const data = await res.json();
      const created: ChatArtifactItem = data.artifact;
      setArtifacts((prev) => [created, ...prev.filter((i) => i.artifact_id !== created.artifact_id)]);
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
        const message =
          typeof body.detail === 'object' && body.detail?.message
            ? body.detail.message
            : 'Artifact was updated by another participant. Reload to see the latest version.';
        throw new Error(message);
      }
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || 'Failed to update artifact');
      }
      const data = await res.json();
      const updated: ChatArtifactItem = data.artifact;
      setArtifacts((prev) =>
        prev.map((item) => (item.artifact_id === updated.artifact_id ? updated : item))
      );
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
        throw new Error(body.detail || 'Failed to delete artifact');
      }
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
      if (!res.ok) return [];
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
