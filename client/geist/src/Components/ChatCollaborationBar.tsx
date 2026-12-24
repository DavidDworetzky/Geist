import React, { useEffect, useState } from 'react';
import { ChatParticipant, ChatPresenceMember } from '../chatTypes';
import { ShareInviteResult, TypingUser } from '../Hooks/useChatCollaboration';

export interface ChatCollaborationBarProps {
  chatId: string | number | null;
  shared: boolean;
  participants: ChatParticipant[];
  presence: ChatPresenceMember[];
  typingUsers: TypingUser[];
  activeRunId: string | null;
  artifactCount: number;
  artifactsOpen: boolean;
  error?: string | null;
  onToggleArtifacts: () => void;
  onInviteParticipant: (pitchblendSub: string, displayName: string) => Promise<ShareInviteResult>;
  onRevokeParticipant: (pitchblendSub: string) => Promise<void>;
}

export default function ChatCollaborationBar({
  chatId,
  shared,
  participants,
  presence,
  typingUsers,
  activeRunId,
  artifactCount,
  artifactsOpen,
  error,
  onToggleArtifacts,
  onInviteParticipant,
  onRevokeParticipant,
}: ChatCollaborationBarProps) {
  const [shareOpen, setShareOpen] = useState(false);
  const [pitchblendSub, setPitchblendSub] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [shareError, setShareError] = useState<string | null>(null);
  const [issuedToken, setIssuedToken] = useState<string | null>(null);

  useEffect(() => {
    setShareOpen(false);
    setPitchblendSub('');
    setDisplayName('');
    setShareError(null);
    setIssuedToken(null);
  }, [chatId]);

  if (chatId === null || `${chatId}`.trim() === '') {
    return null;
  }

  const handleInvite = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!pitchblendSub.trim() || !displayName.trim()) {
      setShareError('Enter both a Pitchblend login ID and display name.');
      return;
    }
    setSubmitting(true);
    setShareError(null);
    setIssuedToken(null);
    try {
      const result = await onInviteParticipant(pitchblendSub, displayName);
      setIssuedToken(result.share_token);
      setPitchblendSub('');
      setDisplayName('');
    } catch (err) {
      setShareError(err instanceof Error ? err.message : 'Unable to share chat');
    } finally {
      setSubmitting(false);
    }
  };

  const handleRevoke = async (sub: string) => {
    setShareError(null);
    try {
      await onRevokeParticipant(sub);
    } catch (err) {
      setShareError(err instanceof Error ? err.message : 'Unable to revoke participant');
    }
  };

  return (
    <div
      className="chat-collab-bar"
      aria-label="Collaborative session controls"
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        padding: '8px 12px',
        borderBottom: '1px solid var(--geist-color-border)',
        background: 'var(--geist-color-surface)',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {shared && (
            <span className="status-badge" data-testid="shared-chat-badge">
              Shared session ({participants.length})
            </span>
          )}
          {presence.length > 0 && (
            <div
              aria-label="Active participants"
              style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}
            >
              {presence.map((member) => (
                <span
                  key={member.sub}
                  className="status-badge"
                  title={`${member.display_name} (${member.role})`}
                >
                  {member.display_name}
                  {member.is_typing ? ' (typing...)' : ''}
                </span>
              ))}
            </div>
          )}
          {typingUsers.length > 0 && (
            <span className="input-help" role="status" aria-live="polite">
              {typingUsers.map((u) => u.display_name).join(', ')}{' '}
              {typingUsers.length === 1 ? 'is' : 'are'} typing...
            </span>
          )}
          {activeRunId && (
            <span className="input-help" role="status" aria-live="polite">
              Live turn active — messages will steer in real time
            </span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            type="button"
            className="button"
            onClick={onToggleArtifacts}
            aria-expanded={artifactsOpen}
          >
            Artifacts ({artifactCount})
          </button>
          <button
            type="button"
            className="button"
            onClick={() => setShareOpen((prev) => !prev)}
            aria-expanded={shareOpen}
          >
            Share
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="input-help">
          {error}
        </div>
      )}

      {shareOpen && (
        <section
          aria-label="Share chat with Pitchblend logins"
          style={{
            padding: 10,
            borderRadius: 'var(--geist-radius-md)',
            border: '1px solid var(--geist-color-border)',
            background: 'var(--geist-color-surface-strong)',
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}
        >
          <p className="input-help" style={{ margin: 0 }}>
            Invite a Pitchblend login to collaborate in this chat. Sharing isolates workspace memory
            and restricts tools to shared chat artifacts.
          </p>
          <form onSubmit={handleInvite} style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <input
              type="text"
              placeholder="Pitchblend login ID (sub / email)"
              aria-label="Pitchblend login ID"
              value={pitchblendSub}
              onChange={(e) => setPitchblendSub(e.target.value)}
            />
            <input
              type="text"
              placeholder="Display name"
              aria-label="Display name"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
            />
            <button type="submit" className="button" disabled={submitting}>
              {submitting ? 'Sharing...' : 'Add collaborator'}
            </button>
          </form>

          {shareError && (
            <div role="alert" className="input-help">
              {shareError}
            </div>
          )}

          {issuedToken && (
            <div role="status" style={{ fontSize: '0.85rem', wordBreak: 'break-all' }}>
              <strong>Chat share token (GeistShare):</strong> <code>{issuedToken}</code>
            </div>
          )}

          {participants.length > 0 && (
            <ul style={{ margin: 0, paddingLeft: 18 }}>
              {participants.map((participant) => (
                <li
                  key={participant.pitchblend_sub}
                  style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}
                >
                  <span>
                    <strong>{participant.display_name}</strong> ({participant.pitchblend_sub}) —{' '}
                    {participant.role}
                  </span>
                  <button
                    type="button"
                    className="button"
                    onClick={() => void handleRevoke(participant.pitchblend_sub)}
                  >
                    Revoke
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
    </div>
  );
}
