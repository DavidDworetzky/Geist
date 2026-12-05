import React, { useState } from 'react';
import BrandMark from './BrandMark';
import { ToolApprovalDecision, ToolCallResult } from '../chatTypes';

/** Arguments longer than this collapse behind an explicit "Show all" toggle. */
export const TOOL_ARGUMENT_PREVIEW_CHARS = 600;

interface LiveCallPanelProps {
  active: boolean;
  status: string;
  audioLevel: number;
  userText: string;
  assistantText: string;
  interruptible?: boolean;
  runId?: string | null;
  toolCalls?: ToolCallResult[];
  onToolApproval?: (runId: string, callId: string, decision: ToolApprovalDecision) => Promise<void>;
  onDelegateLocalTools?: () => void;
}

function formatToolArguments(args: ToolCallResult['arguments'] | undefined): string {
  if (!args || Object.keys(args).length === 0) return '';
  try {
    return JSON.stringify(args, null, 2);
  } catch {
    return String(args);
  }
}

function ToolArguments({ call, open }: { call: ToolCallResult; open: boolean }) {
  const [expanded, setExpanded] = useState(false);
  const formatted = formatToolArguments(call.arguments);
  if (!formatted) return null;
  const truncated = formatted.length > TOOL_ARGUMENT_PREVIEW_CHARS;
  const shown = truncated && !expanded
    ? `${formatted.slice(0, TOOL_ARGUMENT_PREVIEW_CHARS)}…`
    : formatted;

  return (
    <details className="live-call-tool-arguments" aria-label={`${call.name} arguments`} open={open}>
      <summary>Arguments</summary>
      {/* Rendered as a text node so React escapes any markup in model-chosen values. */}
      <pre style={{ marginBottom: 0, whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{shown}</pre>
      {truncated && (
        <button
          type="button"
          className="button button-secondary button-small"
          aria-expanded={expanded}
          onClick={() => setExpanded(value => !value)}
        >
          {expanded ? 'Show less' : `Show all (${formatted.length} characters)`}
        </button>
      )}
    </details>
  );
}

export default function LiveCallPanel({
  active,
  status,
  audioLevel,
  userText,
  assistantText,
  interruptible = true,
  runId = null,
  toolCalls = [],
  onToolApproval,
  onDelegateLocalTools,
}: LiveCallPanelProps) {
  const [pendingCallId, setPendingCallId] = useState<string | null>(null);
  const [approvalError, setApprovalError] = useState('');
  const activeHint = interruptible
    ? 'Speak naturally. You can interrupt at any time.'
    : 'Speak, then pause. Geist answers when you finish.';

  const submitApproval = async (callId: string, decision: ToolApprovalDecision) => {
    if (!runId || !onToolApproval || pendingCallId) return;
    setPendingCallId(callId);
    setApprovalError('');
    try {
      await onToolApproval(runId, callId, decision);
    } catch (error) {
      const detail = error instanceof Error && error.message ? ` ${error.message}` : '';
      setApprovalError(`Could not submit tool approval.${detail}`);
    } finally {
      setPendingCallId(null);
    }
  };

  return (
    <div className="live-call-panel" aria-label="Live voice conversation">
      <div
        className={`live-call-mark${active ? ' active' : ''}`}
        style={{ '--voice-level': audioLevel } as React.CSSProperties}
        aria-hidden="true"
      >
        <BrandMark />
      </div>
      <div className="live-call-status" role="status">{status || 'Ready for a conversation'}</div>
      <div className="live-call-hint">{active ? activeHint : 'Start a continuous voice conversation.'}</div>
      {(userText || assistantText) && (
        <div className="live-call-captions" aria-label="Live captions">
          {userText && <div><strong>You</strong><p>{userText}</p></div>}
          {assistantText && <div><strong>Geist</strong><p>{assistantText}</p></div>}
        </div>
      )}
      {active && onDelegateLocalTools && (userText || assistantText) && (
        <div className="live-call-tool-trigger">
          <button type="button" className="button button-secondary button-small" onClick={onDelegateLocalTools}>
            Run tools on last request
          </button>
        </div>
      )}
      {toolCalls.length > 0 && (
        <div className="live-call-tools" aria-label="Voice tool calls">
          {toolCalls.map(call => {
            const awaitingApproval = call.status === 'awaiting_approval';
            const pending = pendingCallId === call.id;
            return (
              <div key={call.id} className="live-call-tool-item">
                <div>
                  <strong>{call.name}</strong> <span>({call.status})</span>
                </div>
                <ToolArguments call={call} open={awaitingApproval} />
                {awaitingApproval && runId && onToolApproval && (
                  <div className="live-call-approval-actions" role="group" aria-label={`Approval for ${call.name}`}>
                    <small>On-screen approval required (spoken consent does not approve tools).</small>
                    <div>
                      <button
                        type="button"
                        className="button button-primary button-small"
                        disabled={pending}
                        onClick={() => void submitApproval(call.id, 'approve')}
                      >
                        Approve
                      </button>
                      <button
                        type="button"
                        className="button button-secondary button-small"
                        disabled={pending}
                        onClick={() => void submitApproval(call.id, 'deny')}
                      >
                        Deny
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
          {approvalError && <div className="input-banner input-banner-warning" role="alert">{approvalError}</div>}
        </div>
      )}
    </div>
  );
}
