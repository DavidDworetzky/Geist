import React, { useEffect, useId, useRef, useState } from 'react';
import StagePanelIcon from './StagePanelIcon';
import { PrivacyMode } from '../Hooks/useUserSettings';

interface ChatPrivacyControlsProps {
  privacyMode: PrivacyMode;
  memoryEnabled: boolean;
  compact?: boolean;
  disabled?: boolean;
  loading?: boolean;
  error?: string | null;
  onPrivacyModeChange: (mode: PrivacyMode) => void;
  onEnableIncognito: () => void;
}

interface PrivacyOption {
  mode: PrivacyMode;
  label: string;
  compactLabel: string;
  description: string;
}

const PRIVACY_OPTIONS: PrivacyOption[] = [
  {
    mode: 'standard',
    label: 'Standard',
    compactLabel: 'Standard',
    description: 'Local models and configured cloud providers.',
  },
  {
    mode: 'strict_zdr',
    label: 'Strict ZDR',
    compactLabel: 'ZDR',
    description: 'Local models and OpenRouter Zero Data Retention only.',
  },
  {
    mode: 'local_only',
    label: 'Local-Only',
    compactLabel: 'Local-Only',
    description: 'Airgapped local inference; blocks all cloud calls and tools.',
  },
];

export default function ChatPrivacyControls({
  privacyMode,
  memoryEnabled,
  compact = false,
  disabled = false,
  loading = false,
  error = null,
  onPrivacyModeChange,
  onEnableIncognito,
}: ChatPrivacyControlsProps): JSX.Element {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuId = useId();

  const isIncognito = privacyMode === 'local_only' && !memoryEnabled;
  const activeOption = PRIVACY_OPTIONS.find(option => option.mode === privacyMode) ?? PRIVACY_OPTIONS[0];
  const label = isIncognito ? 'Incognito' : activeOption.label;
  const compactLabel = isIncognito ? 'Incognito' : activeOption.compactLabel;
  const interactionDisabled = disabled || loading;

  useEffect(() => {
    if (!open) return;

    const handlePointerDown = (event: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  const selectMode = (mode: PrivacyMode) => {
    setOpen(false);
    if (mode !== privacyMode) {
      onPrivacyModeChange(mode);
    }
    triggerRef.current?.focus();
  };

  const triggerIncognito = () => {
    setOpen(false);
    onEnableIncognito();
    triggerRef.current?.focus();
  };

  return (
    <div
      ref={rootRef}
      className={`chat-memory-scope ${privacyMode !== 'standard' ? 'is-enabled' : 'is-disabled'}${compact ? ' is-compact' : ''}`}
      aria-busy={loading || undefined}
    >
      <button
        ref={triggerRef}
        type="button"
        className="chat-memory-trigger"
        aria-label={`Privacy mode: ${label}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={menuId}
        title={compact ? `Privacy mode: ${label}` : undefined}
        data-privacy-mode={privacyMode}
        disabled={interactionDisabled}
        onClick={() => setOpen(value => !value)}
      >
        <StagePanelIcon name="shield" />
        <span className="chat-memory-trigger-label">
          {compact ? compactLabel : label}
        </span>
        <StagePanelIcon name="chevron" />
      </button>

      {open && (
        <div
          className="chat-memory-menu"
          id={menuId}
          role="menu"
          aria-label="Privacy mode options"
        >
          <div className="chat-memory-menu-section">
            {PRIVACY_OPTIONS.map(option => {
              const selected = option.mode === privacyMode;
              return (
                <button
                  key={option.mode}
                  type="button"
                  className={`chat-memory-option${selected ? ' is-selected' : ''}`}
                  role="menuitemradio"
                  aria-checked={selected}
                  aria-label={option.label}
                  onClick={() => selectMode(option.mode)}
                >
                  <span className="chat-memory-option-marker" aria-hidden="true">
                    {selected ? '✓' : ''}
                  </span>
                  <span className="chat-memory-option-copy">
                    <strong>{option.label}</strong>
                    <small>{option.description}</small>
                  </span>
                </button>
              );
            })}
          </div>

          <div className="chat-memory-menu-divider" />
          <button
            type="button"
            className={`chat-memory-option${isIncognito ? ' is-selected' : ''}`}
            role="menuitem"
            aria-label="Incognito (Local-Only + Memory Off)"
            onClick={triggerIncognito}
          >
            <span className="chat-memory-option-marker" aria-hidden="true">
              {isIncognito ? '✓' : ''}
            </span>
            <span className="chat-memory-option-copy">
              <strong>Incognito</strong>
              <small>Switch to Local-Only and turn off chat memory.</small>
            </span>
          </button>

          {error && (
            <div className="chat-memory-error" role="status">
              {error}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
