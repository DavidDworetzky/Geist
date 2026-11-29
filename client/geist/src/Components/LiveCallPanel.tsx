import React from 'react';
import BrandMark from './BrandMark';
import { ToolApprovalDecision, ToolCallResult } from '../chatTypes';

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
  const activeHint = interruptible
    ? 'Speak naturally. You can interrupt at any time.'
    : 'Speak, then pause. Geist answers when you finish.';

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
          {toolCalls.map(call => (
            <div key={call.id} className="live-call-tool-item">
              <div>
                <strong>{call.name}</strong> <span>({call.status})</span>
              </div>
              {call.status === 'awaiting_approval' && runId && onToolApproval && (
                <div className="live-call-approval-actions" role="group" aria-label={`Approval for ${call.name}`}>
                  <small>On-screen approval required (spoken consent does not approve tools).</small>
                  <div>
                    <button
                      type="button"
                      className="button button-primary button-small"
                      onClick={() => void onToolApproval(runId, call.id, 'approve')}
                    >
                      Approve
                    </button>
                    <button
                      type="button"
                      className="button button-secondary button-small"
                      onClick={() => void onToolApproval(runId, call.id, 'deny')}
                    >
                      Deny
                    </button>
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
