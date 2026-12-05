import React, { useEffect, useState } from 'react';
import { PrivacyMode } from '../Hooks/useUserSettings';

interface PrivacyStatusResponse {
  privacy_mode: PrivacyMode;
  at_rest_encryption_enabled: boolean;
  at_rest_encryption_backend: string;
  at_rest_key_id: string | null;
  credential_storage_backend: string;
  zdr_enforced_providers: string[];
}

interface PrivacySettingsSectionProps {
  privacyMode: PrivacyMode;
  onChange: (mode: PrivacyMode) => void;
}

const PRIVACY_MODE_OPTIONS: Array<{
  value: PrivacyMode;
  title: string;
  description: string;
}> = [
  {
    value: 'standard',
    title: 'Standard',
    description:
      'Allows both local models and configured cloud providers according to your selected model.',
  },
  {
    value: 'strict_zdr',
    title: 'Strict ZDR (Zero Data Retention)',
    description:
      'Allows local models and enforces OpenRouter Zero Data Retention (data_collection: "deny", zdr: true). Blocks hosted providers without ZDR enforcement.',
  },
  {
    value: 'local_only',
    title: 'Local-Only (Airgapped Inference)',
    description:
      'Hard-blocks all outbound cloud LLM inference, backup cloud fallbacks, and outbound cloud tools (web search, cloud image generation).',
  },
];

const PrivacySettingsSection: React.FC<PrivacySettingsSectionProps> = ({
  privacyMode,
  onChange,
}) => {
  const [status, setStatus] = useState<PrivacyStatusResponse | null>(null);

  useEffect(() => {
    let active = true;
    void fetch('/api/v1/user-settings/privacy-status', { cache: 'no-store' })
      .then(async response => {
        if (!response.ok) return null;
        return (await response.json()) as PrivacyStatusResponse;
      })
      .then(data => {
        if (active && data) {
          setStatus(data);
        }
      })
      .catch(() => {
        // Non-fatal diagnostic banner
      });
    return () => {
      active = false;
    };
  }, [privacyMode]);

  return (
    <section className="settings-section" aria-label="Privacy and Data Protection">
      <header className="settings-section-header">
        <h3>Privacy and Data Protection</h3>
        <p>Control outbound cloud inference boundaries and inspect local data protection status.</p>
      </header>

      <div className="settings-field" role="radiogroup" aria-label="Privacy posture">
        <span className="settings-label">Inference privacy mode</span>
        {PRIVACY_MODE_OPTIONS.map(option => {
          const selected = privacyMode === option.value;
          return (
            <label
              key={option.value}
              className="settings-readonly-item"
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                gap: '0.75rem',
                cursor: 'pointer',
                marginBottom: '0.5rem',
              }}
            >
              <input
                type="radio"
                name="privacy_mode"
                value={option.value}
                checked={selected}
                onChange={() => onChange(option.value)}
              />
              <div>
                <div className="settings-label">{option.title}</div>
                <p className="settings-description">{option.description}</p>
              </div>
            </label>
          );
        })}
      </div>

      {status && (
        <div className="settings-field">
          <span className="settings-label">Local data protection status</span>
          <div className="settings-readonly-item" style={{ marginBottom: '0.5rem' }}>
            <span>At-rest SQLite &amp; file encryption:</span>{' '}
            <span className="settings-value-pill">
              {status.at_rest_encryption_enabled
                ? `Enabled (${status.at_rest_encryption_backend})`
                : `Inactive (${status.at_rest_encryption_backend})`}
            </span>
          </div>
          <div className="settings-readonly-item">
            <span>API key storage backend:</span>{' '}
            <span className="settings-value-pill">{status.credential_storage_backend}</span>
          </div>
        </div>
      )}
    </section>
  );
};

export default PrivacySettingsSection;
