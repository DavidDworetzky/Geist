import { MediaCard } from '../Media';
import { SavedScreenshots } from './ChatImages';
import React, { forwardRef, memo, useState } from 'react';
import CitedAnswer from './CitedAnswer';
import type { MessageMatch } from './ChatMessageSearch';
import { useBranding } from '../branding';
import { ChatHistory, ChatPair, ToolApprovalDecision, ToolCallStatus } from '../chatTypes';


const statusLabel = (status: ToolCallStatus | string): string =>
  status.replace(/_/g, ' ');

const statusTone = (status: ToolCallStatus): string => {
  if (status === 'succeeded') return 'success';
  if (status === 'failed' || status === 'cancelled') return 'danger';
  if (status === 'awaiting_approval') return 'warning';
  return '';
};

const approvalChoices: { decision: ToolApprovalDecision; label: string }[] = [
  { decision: 'approve', label: 'Approve once' },
  { decision: 'session', label: 'Allow for this chat' },
  { decision: 'always', label: 'Always allow' },
  { decision: 'deny', label: 'Deny' }
];

function shouldShowAgenticPlan(orchestration: ChatPair['orchestration']): boolean {
  if (!orchestration) {
    return false;
  }
  if (orchestration.tasks.length > 0 || orchestration.decomposition_warning) {
    return true;
  }
  return Boolean(
    orchestration.goal_status
      && orchestration.goal_status !== 'active'
      && orchestration.goal_status !== 'complete',
  );
}

interface ChatTextAreaProps extends ChatHistory {
  onReuseImage?: (id: string) => void;
  chatId?: number | null;
  onOpenSource?: (match: MessageMatch) => void;
  isLoading?: boolean;
  onToolApproval?: (
    runId: string,
    callId: string,
    decision: ToolApprovalDecision,
  ) => void | Promise<void>;
  onRevertToolCall?: (
    runId: string,
    callId: string,
    force?: boolean,
  ) => void | Promise<void>;
}

const isFileMutationTool = (name: string): boolean =>
  name === 'workspace.write_file' || name === 'workspace.edit_file';

const diffLineClassName = (line: string): string => {
  if (line.startsWith('@@')) return 'tool-diff-line tool-diff-hunk';
  if (/^(\+\+\+|---) /.test(line)) return 'tool-diff-line tool-diff-meta';
  if (line.startsWith('+')) return 'tool-diff-line tool-diff-add';
  if (line.startsWith('-')) return 'tool-diff-line tool-diff-del';
  return 'tool-diff-line tool-diff-ctx';
};

const ChatTurn = memo(({ element, onToolApproval, onRevertToolCall, chatId, onOpenSource, onReuseImage }: {
  onReuseImage: ChatTextAreaProps['onReuseImage'];
  chatId: ChatTextAreaProps['chatId'];
  onOpenSource: ChatTextAreaProps['onOpenSource'];
  element: ChatPair;
  onToolApproval: ChatTextAreaProps['onToolApproval'];
  onRevertToolCall: ChatTextAreaProps['onRevertToolCall'];
}) => {
  const [answeredCallIds, setAnsweredCallIds] = useState<Set<string>>(new Set());
  const [standingGrantUnavailable, setStandingGrantUnavailable] = useState<Set<string>>(new Set());
  const [approvalErrors, setApprovalErrors] = useState<Record<string, string>>({});
  const [revertedCallIds, setRevertedCallIds] = useState<Set<string>>(new Set());
  const [revertingCallIds, setRevertingCallIds] = useState<Set<string>>(new Set());
  const [revertErrors, setRevertErrors] = useState<Record<string, string>>({});
  const [revertConflicts, setRevertConflicts] = useState<Set<string>>(new Set());

  const revertToolCall = async (runId: string, callId: string, force = false) => {
    const key = `${runId}:${callId}`;
    setRevertingCallIds((prev) => new Set(prev).add(key));
    setRevertErrors((prev) => ({ ...prev, [key]: '' }));
    try {
      await onRevertToolCall?.(runId, callId, force);
      setRevertedCallIds((prev) => new Set(prev).add(key));
      setRevertConflicts((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
    } catch (error) {
      const isConflict = error instanceof Error && error.name === 'RevertConflict';
      const message = error instanceof Error
        ? error.message.replace(/\s*\(pass force=true to override\)/, '')
        : 'Revert failed.';
      setRevertErrors((prev) => ({ ...prev, [key]: message }));
      if (isConflict) {
        setRevertConflicts((prev) => new Set(prev).add(key));
      }
    } finally {
      setRevertingCallIds((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
    }
  };

  const answerApproval = async (runId: string, callId: string, decision: ToolApprovalDecision) => {
    const key = `${runId}:${callId}`;
    setAnsweredCallIds((prev) => new Set(prev).add(key));
    setApprovalErrors((prev) => ({ ...prev, [key]: '' }));
    try {
      await onToolApproval?.(runId, callId, decision);
    } catch (error) {
      if (error instanceof Error && error.name === 'ApprovalUnavailable') {
        setApprovalErrors((prev) => ({ ...prev, [key]: 'This approval or decision is no longer available. Wait for an updated tool call.' }));
        return;
      }
      setAnsweredCallIds((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
      if (error instanceof Error && error.name === 'ApprovalDecisionRejected') {
        setStandingGrantUnavailable((prev) => new Set(prev).add(key));
        setApprovalErrors((prev) => ({ ...prev, [key]: 'This tool needs invocation approval. Choose Approve once or Deny.' }));
        return;
      }
      setApprovalErrors((prev) => ({ ...prev, [key]: 'Approval could not be submitted. Please retry.' }));
    }
  };
  const [revealedContent, setRevealedContent] = useState<Record<string, string>>({});

  const revealBlockedContent = async (callId: string, blockedId: string) => {
    try {
      const response = await fetch(`/api/v1/security/blocked/${encodeURIComponent(blockedId)}`);
      if (response.status === 404) {
        throw new Error('Blocked content is no longer available (expired or cleared on restart).');
      }
      if (!response.ok) throw new Error(`Reveal failed: ${response.status}`);
      const body = await response.json();
      setRevealedContent((current) => ({ ...current, [callId]: body.content }));
    } catch (reason) {
      setRevealedContent((current) => ({
        ...current,
        [callId]: reason instanceof Error ? reason.message : 'Reveal failed',
      }));
    }
  };

  return (
        <div className="chat-turn">
          <div className="chat-message chat-message-user">
            <span className="chat-speaker">User</span>
            {element.user}
            {chatId != null && element.image_ids && element.image_ids.length > 0 && (
              <SavedScreenshots chatId={chatId} ids={element.image_ids} reuse={onReuseImage} />
            )}
          </div>
          <div className="chat-message chat-message-ai">
            <span className="chat-speaker">Geist</span>
            <CitedAnswer turn={element} chatId={chatId} onOpen={onOpenSource} />
          </div>

          {element.model_load
            && !element.model_load.error_code
            && (element.model_load.state === 'loading' || element.model_load.state === 'failed')
            && (
            <div
              aria-live="polite"
              aria-label="Model loading status"
              role="status"
              className={`model-load-indicator model-load-${element.model_load.state}`}
            >
              <strong>{element.model_load.model_id}</strong>
              <span>{element.model_load.detail}</span>
            </div>
          )}

          {element.status && element.status !== 'completed' && element.status !== 'model_loading' && (
            <div aria-live="polite" className="input-help">
              Turn status: {statusLabel(element.status)}
            </div>
          )}

          {shouldShowAgenticPlan(element.orchestration) && element.orchestration && (
            <section className="agentic-progress" aria-label="Agentic progress">
              <div className="agentic-progress-header">
                <strong>Agentic plan</strong>
                {element.orchestration.goal_status && (
                  <span className="status-badge">
                    {statusLabel(element.orchestration.goal_status)}
                  </span>
                )}
                {element.orchestration.tasks.length > 0 && (
                  <span className="input-help">
                    Steps {element.orchestration.tasks.filter((task) => task.status === 'completed').length}/{element.orchestration.tasks.length} completed
                  </span>
                )}
              </div>
              {element.orchestration.decomposition_warning && (
                <div className="input-help">{element.orchestration.decomposition_warning}</div>
              )}
              <ol className="agentic-task-list">
                {element.orchestration.tasks.map((task) => (
                  <li key={task.id} className={`agentic-task agentic-task-${task.status}`}>
                    <span aria-hidden="true">
                      {task.status === 'completed' ? '\u2713' : task.status === 'blocked' ? '!' : '\u25cb'}
                    </span>
                    <span>
                      <strong>{task.title}</strong>
                      {task.evidence && <small>{task.evidence}</small>}
                      {task.skip_reason && <small>Skipped: {task.skip_reason}</small>}
                    </span>
                  </li>
                ))}
              </ol>
            </section>
          )}
          {(element.instructions ?? element.orchestration?.instructions)?.map((instruction) => (
            <p key={instruction.id}>Your instruction ({instruction.status}): {instruction.text}</p>
          ))}

          {element.tool_calls?.map((toolCall) => {
            const needsApproval =
              toolCall.status === 'awaiting_approval' ||
              (toolCall.status === 'proposed' && toolCall.requires_approval);

            return (
              <div
                key={toolCall.id}
                data-testid={`tool-call-${toolCall.id}`}
                aria-live="polite"
                style={{
                  maxWidth: 'min(820px, 92%)',
                  padding: '10px 12px',
                  color: 'var(--geist-color-text)',
                  background: 'var(--geist-color-surface-strong)',
                  border: '1px solid var(--geist-color-border)',
                  borderRadius: 'var(--geist-radius-lg)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong>{toolCall.name}</strong>{' '}
                  <span className={`status-badge ${statusTone(toolCall.status)}`.trim()}>
                    ({statusLabel(toolCall.status)})
                  </span>
                </div>

                {needsApproval && ['image.generate_local', 'video.generate_local'].includes(toolCall.name) && (
                  <p>
                    Local generation · {toolCall.name === 'image.generate_local' ? 'FLUX.2 Klein 4B' : 'Wan 2.1 T2V 1.3B'}.
                    This may pause local chat while the GPU is busy.
                  </p>
                )}
                {needsApproval && toolCall.name === 'video.generate_local' && toolCall.preview?.loras && (
                  <p>LoRAs · {toolCall.preview.loras.map(a => a.name + ' × ' + a.weight).join(', ') || 'Off'}</p>
                )}
                {isFileMutationTool(toolCall.name) && toolCall.preview && (toolCall.preview.diff || toolCall.preview.error) ? (
                  <>
                  <div className="tool-diff-card" data-testid={`tool-diff-${toolCall.id}`}>
                    <div className="tool-diff-header">
                      <span className="tool-diff-path">
                        {toolCall.preview.path || String(toolCall.arguments?.path ?? '')}
                      </span>
                      {toolCall.preview.before_sha256 && (
                        <span className="tool-diff-sha" title={`Preimage SHA-256: ${toolCall.preview.before_sha256}`}>
                          pre {toolCall.preview.before_sha256.slice(0, 8)}
                        </span>
                      )}
                      {toolCall.preview.after_sha256 && (
                        <span className="tool-diff-sha" title={`Postimage SHA-256: ${toolCall.preview.after_sha256}`}>
                          post {toolCall.preview.after_sha256.slice(0, 8)}
                        </span>
                      )}
                    </div>
                    {toolCall.preview.error ? (
                      <div className="ErrorMessage" style={{ marginTop: 4 }}>{toolCall.preview.error}</div>
                    ) : (
                      <pre className="tool-diff-lines" aria-label={`Diff preview for ${toolCall.preview.path || 'file'}`}>
                        {(toolCall.preview.diff ?? '').split('\n').map((line, lineIndex) => (
                          <div key={lineIndex} className={diffLineClassName(line)}>
                            {line || ' '}
                          </div>
                        ))}
                      </pre>
                    )}
                    {toolCall.preview.diff_truncated && (
                      <div role="note" className="input-help" style={{ marginTop: 4 }}>
                        Diff truncated. Review the full arguments below before approving.
                      </div>
                    )}
                  </div>
                  {toolCall.preview.diff_truncated && (
                    <details aria-label={`${toolCall.name} arguments`} open={needsApproval} style={{ marginTop: 8 }}>
                      <summary>Arguments</summary>
                      <pre style={{ marginBottom: 0, whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
                        {JSON.stringify(toolCall.arguments ?? {}, null, 2)}
                      </pre>
                    </details>
                  )}
                  </>
                ) : (
                  Object.keys(toolCall.arguments ?? {}).length > 0 && (
                    <details aria-label={`${toolCall.name} arguments`} open={needsApproval} style={{ marginTop: 8 }}>
                      <summary>Arguments</summary>
                      <pre style={{ marginBottom: 0, whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
                        {JSON.stringify(toolCall.arguments ?? {}, null, 2)}
                      </pre>
                    </details>
                  )
                )}

                {needsApproval && (
                  <div style={{ marginTop: 8 }}>
                    <div className="input-help">Approval required</div>
                  </div>
                )}
                {toolCall.status === 'awaiting_approval'
                  && element.run_id
                  && onToolApproval
                  && (
                  <div
                    role="group"
                    aria-label={`Approve ${toolCall.name}`}
                    style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 8 }}
                  >
                    {approvalChoices.filter((choice) => (toolCall.can_grant && !standingGrantUnavailable.has(`${element.run_id}:${toolCall.id}`))
                      || choice.decision === 'approve' || choice.decision === 'deny').map((choice) => (
                      <button
                        key={choice.decision}
                        type="button"
                        className={`button button-small ${choice.decision === 'deny' ? 'button-danger' : 'button-secondary'}`}
                        disabled={answeredCallIds.has(`${element.run_id}:${toolCall.id}`)}
                        onClick={() => { void answerApproval(element.run_id as string, toolCall.id, choice.decision); }}
                      >
                        {choice.label}
                      </button>
                    ))}
                    {approvalErrors[`${element.run_id}:${toolCall.id}`] && (
                      <div role="alert">{approvalErrors[`${element.run_id}:${toolCall.id}`]}</div>
                    )}
                  </div>
                )}
                {toolCall.result_summary && <div style={{ marginTop: 8 }}>{toolCall.result_summary}</div>}
                {toolCall.status === 'succeeded'
                  && toolCall.preview?.revertible
                  && element.run_id
                  && onRevertToolCall
                  && (() => {
                    const revertKey = `${element.run_id}:${toolCall.id}`;
                    const isReverted = revertedCallIds.has(revertKey);
                    const isReverting = revertingCallIds.has(revertKey);
                    const revertError = revertErrors[revertKey];
                    return (
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="button button-small button-secondary"
                          disabled={isReverted || isReverting}
                          onClick={() => { void revertToolCall(element.run_id as string, toolCall.id); }}
                        >
                          {isReverted ? 'Reverted' : isReverting ? 'Reverting…' : 'Revert edit'}
                        </button>
                        {revertConflicts.has(revertKey) && !isReverted && (
                          <button
                            type="button"
                            className="button button-small button-danger"
                            disabled={isReverting}
                            onClick={() => {
                              if (window.confirm('The file changed after this edit. Overwrite it with the pre-edit contents?')) {
                                void revertToolCall(element.run_id as string, toolCall.id, true);
                              }
                            }}
                          >
                            Force revert
                          </button>
                        )}
                        {revertError && (
                          <div role="alert" className="ErrorMessage">{revertError}</div>
                        )}
                      </div>
                    );
                  })()}
                {toolCall.error && (
                  <div className="ErrorMessage" style={{ marginTop: 8 }}>{toolCall.error}</div>
                )}
                {toolCall.blocked_content_id && !revealedContent[toolCall.id] && (
                  <button
                    className="button button-small"
                    type="button"
                    style={{ marginTop: 8 }}
                    onClick={() => void revealBlockedContent(
                      toolCall.id,
                      toolCall.blocked_content_id as string,
                    )}
                  >
                    Reveal blocked original
                  </button>
                )}
                {revealedContent[toolCall.id] && (
                  <details style={{ marginTop: 8 }}>
                    <summary>Blocked original (not sent to the model)</summary>
                    <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
                      {revealedContent[toolCall.id]}
                    </pre>
                  </details>
                )}
              </div>
            );
          })}

          {element.artifacts?.map((artifact) => {
            if (artifact.kind === 'media_job' && /^[a-f0-9]{32}$/.test(artifact.id)) {
              return <MediaCard key={artifact.id} id={artifact.id} />;
            }
            const src = artifact.data_base64
              ? `data:${artifact.mime_type};base64,${artifact.data_base64}`
              : artifact.url;

            if (artifact.kind === 'image' && src) {
              return (
                <img
                  key={artifact.id}
                  src={src}
                  alt={artifact.filename ?? 'Generated artifact'}
                  style={{
                    maxWidth: 360,
                    width: '100%',
                    height: 'auto',
                    borderRadius: 'var(--geist-radius-lg)',
                    border: '1px solid var(--geist-color-border)',
                  }}
                />
              );
            }

            if (artifact.url) {
              return (
                <div key={artifact.id} className="input-help">
                  Artifact:{' '}
                  <a href={artifact.url} target="_blank" rel="noreferrer">
                    {artifact.filename ?? artifact.id}
                  </a>
                </div>
              );
            }

            return (
              <div key={artifact.id} className="input-help">
                Artifact: {artifact.filename ?? artifact.id}
              </div>
            );
          })}
        </div>
  );
});
ChatTurn.displayName = 'ChatTurn';

const ChatTextArea = forwardRef<HTMLDivElement, ChatTextAreaProps>((props, ref) => {
  const { productName } = useBranding();
  const isEmpty = props.chatHistory.length === 0 && !props.isLoading;
  return (
    <div ref={ref} className={`chat-history${isEmpty ? ' chat-history-empty' : ''}`}>
      {isEmpty && (
        <div className="chat-empty-state">Chat with {productName?.trim() || 'Geist'}</div>
      )}
      {props.chatHistory.map((element, index) => (
        <ChatTurn
          key={element.run_id ?? element.turn_id ?? index}
          element={element}
          chatId={props.chatId}
          onReuseImage={props.onReuseImage}
          onOpenSource={props.onOpenSource}
          onToolApproval={props.onToolApproval}
          onRevertToolCall={props.onRevertToolCall}
        />
      ))}
      {props.isLoading && (
        <div
          className="chat-loading-indicator"
          role="status"
          aria-label="Geist is responding"
        >
          <span className="chat-loading-dot" aria-hidden="true" />
          <span className="chat-loading-dot" aria-hidden="true" />
          <span className="chat-loading-dot" aria-hidden="true" />
        </div>
      )}
    </div>
  );
});

ChatTextArea.displayName = 'ChatTextArea';

export default ChatTextArea;
