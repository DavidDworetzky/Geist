import React, { useCallback, useEffect, useState } from 'react';

interface ProviderCredentialStatus {
  provider_id: string;
  display_name: string;
  configured: boolean;
  source: 'keychain' | 'vault' | 'environment' | 'none' | string;
  key_hint: string | null;
  storage_backend: string | null;
  updated_at: string | null;
}

interface ProviderCredentialsListResponse {
  storage_backend: string;
  providers: ProviderCredentialStatus[];
}

const BACKEND_LABELS: Record<string, string> = {
  macos_keychain: 'macOS Keychain',
  linux_secret_service: 'Linux Secret Service',
  windows_dpapi: 'Windows DPAPI',
  master_key_vault: 'Encrypted Local Vault (safeStorage)',
  unavailable: 'Environment Variables Only',
};

const SOURCE_LABELS: Record<string, string> = {
  keychain: 'Stored in OS Keychain',
  vault: 'Stored in Encrypted Vault',
  environment: 'Environment variable',
  none: 'Not configured',
};

const ProviderCredentialsSection: React.FC = () => {
  const [providers, setProviders] = useState<ProviderCredentialStatus[]>([]);
  const [storageBackend, setStorageBackend] = useState<string>('unavailable');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [draftKeys, setDraftKeys] = useState<Record<string, string>>({});
  const [busyProvider, setBusyProvider] = useState<string | null>(null);

  const loadCredentials = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await fetch('/api/v1/credentials/providers', {
        cache: 'no-store',
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || `Failed to load provider credentials (${response.status})`);
      }
      const data: Partial<ProviderCredentialsListResponse> = await response.json();
      setStorageBackend(data?.storage_backend || 'unavailable');
      setProviders(Array.isArray(data?.providers) ? data.providers : []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load provider credentials');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCredentials();
  }, [loadCredentials]);

  const handleSaveKey = async (providerId: string) => {
    const rawKey = (draftKeys[providerId] || '').trim();
    if (!rawKey) {
      return;
    }
    try {
      setBusyProvider(providerId);
      setError(null);
      setNotice(null);
      const response = await fetch(`/api/v1/credentials/providers/${encodeURIComponent(providerId)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        cache: 'no-store',
        body: JSON.stringify({ api_key: rawKey }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || `Failed to save API key (${response.status})`);
      }
      const updated: ProviderCredentialStatus = await response.json();
      setProviders(current =>
        current.map(item => (item.provider_id === updated.provider_id ? updated : item)),
      );
      setDraftKeys(current => ({ ...current, [providerId]: '' }));
      setNotice(`Saved API key for ${updated.display_name} securely.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save API key');
    } finally {
      setBusyProvider(null);
    }
  };

  const handleDeleteKey = async (provider: ProviderCredentialStatus) => {
    try {
      setBusyProvider(provider.provider_id);
      setError(null);
      setNotice(null);
      const response = await fetch(
        `/api/v1/credentials/providers/${encodeURIComponent(provider.provider_id)}`,
        {
          method: 'DELETE',
          cache: 'no-store',
        },
      );
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || `Failed to remove API key (${response.status})`);
      }
      const updated: ProviderCredentialStatus = await response.json();
      setProviders(current =>
        current.map(item => (item.provider_id === updated.provider_id ? updated : item)),
      );
      setNotice(`Removed stored API key for ${provider.display_name}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to remove API key');
    } finally {
      setBusyProvider(null);
    }
  };

  const backendLabel = BACKEND_LABELS[storageBackend] || storageBackend;

  return (
    <section className="settings-section" aria-label="Provider API Keys">
      <header className="settings-section-header">
        <h3>Provider API Keys</h3>
        <p>
          API keys are stored in {backendLabel} and never written to SQLite or returned after saving.
        </p>
      </header>

      {error && <div className="notice notice-error">{error}</div>}
      {notice && <div className="notice notice-success">{notice}</div>}

      {loading ? (
        <p className="settings-description">Loading provider credential status...</p>
      ) : (
        <div className="settings-field">
          {providers.map(provider => {
            const draft = draftKeys[provider.provider_id] || '';
            const isBusy = busyProvider === provider.provider_id;
            const hasStoredSecret = provider.source === 'keychain' || provider.source === 'vault';
            return (
              <div
                key={provider.provider_id}
                className="settings-readonly-item"
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '0.75rem',
                  marginBottom: '0.75rem',
                }}
              >
                <div>
                  <span className="settings-label">{provider.display_name}</span>
                  <div className="settings-description">
                    {SOURCE_LABELS[provider.source] || provider.source}
                    {provider.key_hint ? ` (${provider.key_hint})` : ''}
                  </div>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <input
                    type="password"
                    autoComplete="off"
                    spellCheck={false}
                    aria-label={`${provider.display_name} API key`}
                    placeholder={provider.configured ? 'Replace API key...' : 'Enter API key...'}
                    value={draft}
                    disabled={isBusy}
                    onChange={(event) =>
                      setDraftKeys(current => ({
                        ...current,
                        [provider.provider_id]: event.target.value,
                      }))
                    }
                  />
                  <button
                    type="button"
                    className="button button-secondary button-small"
                    disabled={isBusy || !draft.trim()}
                    onClick={() => void handleSaveKey(provider.provider_id)}
                  >
                    {isBusy ? 'Saving...' : 'Save'}
                  </button>
                  {hasStoredSecret && (
                    <button
                      type="button"
                      className="button button-secondary button-small"
                      disabled={isBusy}
                      onClick={() => void handleDeleteKey(provider)}
                    >
                      Remove
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};

export default ProviderCredentialsSection;
