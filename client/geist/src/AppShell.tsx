import React, { ReactNode, useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import useLocalArtifacts, {
  installProgress,
  isArtifactInstalling,
  LocalArtifact,
} from './Hooks/useLocalArtifacts';
import useUserSettings from './Hooks/useUserSettings';
import useAvailableModels from './Hooks/useAvailableModels';
import { useBranding } from './branding';
import BrandMark from './Components/BrandMark';
import ProfileSwitcher from './Components/ProfileSwitcher';

interface ShellProps {
  children: ReactNode;
}

interface NavItem {
  name: string;
  path: string;
  description: string;
  icon: JSX.Element;
}

const navItems: NavItem[] = [
  {
    name: 'Chat',
    path: '/chat',
    description: 'Conversations',
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M4.5 5.5A3.5 3.5 0 0 1 8 2h8a3.5 3.5 0 0 1 3.5 3.5v6A3.5 3.5 0 0 1 16 15h-3.4l-4.1 4.1A1.2 1.2 0 0 1 6.5 18v-3.1a3.5 3.5 0 0 1-2-3.2v-6.2Z" />
      </svg>
    ),
  },
  {
    name: 'Media',
    path: '/media',
    description: 'Generated images and videos',
    icon: <svg viewBox="0 0 24 24" aria-hidden="true"><path fillRule="evenodd" d="M3 3h18v18H3zM5 5v11l5-6 4 5 2-2 3 3V5zM17 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0"/></svg>,
  },
  {
    name: 'Models',
    path: '/models',
    description: 'Local and online',
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 2.5 20.25 7v10L12 21.5 3.75 17V7L12 2.5Zm0 2.28L6.26 7.9 12 11.02l5.74-3.12L12 4.78Zm-6.25 5v6.04L11 18.7v-6.04L5.75 9.78Zm7.25 8.92 5.25-2.88V9.78L13 12.66v6.04Z" />
      </svg>
    ),
  },
  {
    name: 'Activity',
    path: '/activity',
    description: 'Results and usage',
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path fillRule="evenodd" d="M4 3h16l3 10v8H1v-8L4 3Zm1.5 2-2.1 7H9l1.5 3h3l1.5-3h5.6l-2.1-7h-13ZM3 14v5h18v-5h-4.75l-1.5 3h-5.5l-1.5-3H3Z" />
      </svg>
    ),
  },
  {
    name: 'Agents',
    path: '/agents',
    description: 'Profiles and controls',
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path fillRule="evenodd" d="M9 3a5 5 0 1 0 0 10A5 5 0 0 0 9 3Zm0 2a3 3 0 1 0 0 6A3 3 0 0 0 9 5ZM1 21a8 7 0 0 1 16 0h-2a6 5 0 0 0-12 0H1Zm15-9a4 4 0 1 0 0-8v2a2 2 0 1 1 0 4v2Zm1 2a7 7 0 0 1 6 7h-2a5 5 0 0 0-4-5v-2Z" />
      </svg>
    ),
  },
  {
    name: 'Settings',
    path: '/settings',
    description: 'Defaults',
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M10.6 2h2.8l.55 2.37c.58.18 1.13.41 1.64.69l2.07-1.29 1.98 1.98-1.29 2.07c.28.51.51 1.06.69 1.64L22 10.6v2.8l-2.37.55a7.94 7.94 0 0 1-.69 1.64l1.29 2.07-1.98 1.98-2.07-1.29c-.51.28-1.06.51-1.64.69L13.4 22h-2.8l-.55-2.37a7.94 7.94 0 0 1-1.64-.69l-2.07 1.29-1.98-1.98 1.29-2.07a7.94 7.94 0 0 1-.69-1.64L2 13.4v-2.8l2.37-.55c.18-.58.41-1.13.69-1.64L3.77 6.34l1.98-1.98 2.07 1.29c.51-.28 1.06-.51 1.64-.69L10.6 2Zm1.4 6.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z" />
      </svg>
    ),
  },
  {
    name: 'Tools',
    path: '/tools',
    description: 'Tools and MCPs',
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M8.5 3a3.5 3.5 0 1 0 0 7h1v4h-1a3.5 3.5 0 1 0 3.35 4.5h2.3A3.5 3.5 0 1 0 17.5 14h-1v-4h1A3.5 3.5 0 1 0 14.15 5.5h-2.3A3.5 3.5 0 0 0 8.5 3Zm0 2a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3Zm7 2.5h-3v9h3v-1h2a1.5 1.5 0 1 1-1.5 1.5v-1h-4v1a1.5 1.5 0 1 1-1.5-1.5h1v-9h-1v1A1.5 1.5 0 1 1 12 6h4v-1a1.5 1.5 0 1 1 1.5 1.5h-2v1Z" />
      </svg>
    ),
  },
  {
    name: 'Files',
    path: '/files',
    description: 'Local context',
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M5 3.75C5 2.78 5.78 2 6.75 2h6.1c.46 0 .91.18 1.24.51l4.4 4.4c.33.33.51.78.51 1.24v12.1c0 .97-.78 1.75-1.75 1.75H6.75C5.78 22 5 21.22 5 20.25V3.75Zm8 0V8h4.25L13 3.75Z" />
      </svg>
    ),
  },
];

function pageTitle(pathname: string): string {
  if (pathname.startsWith('/agents')) return 'Agents';
  if (pathname.startsWith('/activity')) return 'Activity';
  if (pathname.startsWith('/workflows')) return 'Workflows';
  if (pathname.startsWith('/files')) return 'Files';
  if (pathname.startsWith('/media')) return 'Media';
  if (pathname.startsWith('/models')) return 'Models';
  if (pathname.startsWith('/tools')) return 'Tools';
  if (pathname.startsWith('/settings')) return 'Settings';
  return 'Chat';
}

function PairedModelPicker({ provider, model }: { provider: string; model: string }) {
  const { models } = useAvailableModels();
  const { updateSettings } = useUserSettings();
  const [error, setError] = useState('');
  const peers = Object.entries(models?.providers || {}).filter(([id]) => id.startsWith('geist-host-'));
  return <><select aria-label="Inference host and model" value={provider} onChange={async event => {
    const target = peers.find(([id]) => id === event.target.value);
    if (!target?.[1][0]) return;
    try {
      await updateSettings({ default_agent_type: 'online', default_online_provider: target[0],
                             default_online_model: target[1][0].id });
      setError('');
    } catch { setError('Could not select inference host.'); }
  }}>
    {!peers.some(([id]) => id === provider) && <option value={provider}>{model} &middot; Paired host</option>}
    {peers.map(([id, entries]) => <option key={id} value={id}>{entries[0]?.name}</option>)}
  </select>{error && <span role="alert">{error}</span>}</>;
}

function RuntimeSummary(): JSX.Element {
  const { settings, loading } = useUserSettings();
  const mode = settings?.default_agent_type || 'local';
  const {
    artifacts,
    loading: artifactsLoading,
    loaded: artifactsLoaded,
    error: artifactsError,
    refreshLocalArtifacts,
    activateArtifact,
    downloadArtifact,
  } = useLocalArtifacts({
    enabled: mode === 'local',
    pollWhileBusy: true,
  });
  const [pendingArtifactId, setPendingArtifactId] = useState<string | null>(null);
  const [savingModel, setSavingModel] = useState(false);
  const [modelSaveError, setModelSaveError] = useState<string | null>(null);
  const compatibleArtifacts = artifacts.filter(artifact => artifact.supported !== false
    && (!artifact.modality || artifact.modality === 'llm'));

  const model = mode === 'online'
    ? settings?.default_online_model
    : settings?.default_local_model;
  const configuredArtifact = settings
    ? compatibleArtifacts.find(
      artifact => artifact.id === settings.default_local_artifact_id,
    ) ?? compatibleArtifacts.find(
      artifact => artifact.model_id === settings.default_local_model,
    )
    : undefined;
  const pendingArtifact = compatibleArtifacts.find(artifact => artifact.id === pendingArtifactId);
  const selectedArtifact = pendingArtifact ?? configuredArtifact;
  const installingArtifact = isArtifactInstalling(configuredArtifact)
    ? configuredArtifact
    : undefined;
  const anyArtifactInstalling = compatibleArtifacts.some(isArtifactInstalling);
  const installState = installProgress(installingArtifact);
  const selectionStartsInstall = Boolean(
    savingModel && pendingArtifact && pendingArtifact.status !== 'installed',
  );
  const catalogLoading = mode === 'local' && artifactsLoading && !artifactsLoaded;
  const modelControlBusy = catalogLoading || savingModel;
  const selectedArtifactId = pendingArtifactId ?? selectedArtifact?.id ?? '';
  const noCompatibleModels = artifactsLoaded && compatibleArtifacts.length === 0;

  if (loading) {
    return <span className="runtime-chip">Loading…</span>;
  }

  if (!settings) {
    return <span className="runtime-chip runtime-chip-warning">Settings unavailable</span>;
  }

  const handleLocalModelChange = async (event: React.ChangeEvent<HTMLSelectElement>) => {
    const nextArtifact = compatibleArtifacts.find(artifact => artifact.id === event.target.value);
    if (!nextArtifact) return;

    setPendingArtifactId(nextArtifact.id);
    setSavingModel(true);
    setModelSaveError(null);

    try {
      if (nextArtifact.status !== 'installed' && !isArtifactInstalling(nextArtifact)) {
        await downloadArtifact(nextArtifact);
      }
      await activateArtifact(nextArtifact);
    } catch (error) {
      setModelSaveError(error instanceof Error ? error.message : 'Could not select model.');
    } finally {
      setPendingArtifactId(null);
      setSavingModel(false);
    }
  };

  const retryInstall = async (artifact: LocalArtifact) => {
    setModelSaveError(null);
    try {
      await downloadArtifact(artifact);
    } catch (error) {
      setModelSaveError(error instanceof Error ? error.message : 'Could not install model.');
    }
  };

  return (
    <div className="runtime-summary" aria-label="Current runtime">
      <span className="runtime-chip">{mode}</span>
      {mode === 'online' && !settings.default_online_provider?.startsWith('geist-host-') && (
        <span className="runtime-chip">{settings.default_online_provider}</span>
      )}
      {mode === 'local' ? (
        <div className="runtime-model-control">
          <select
            aria-busy={modelControlBusy || anyArtifactInstalling || undefined}
            aria-label="Local model"
            aria-invalid={modelSaveError ? 'true' : undefined}
            className="runtime-model runtime-model-select"
            disabled={modelControlBusy || anyArtifactInstalling || noCompatibleModels}
            onChange={handleLocalModelChange}
            title={selectedArtifact?.display_name ?? model ?? 'No model selected'}
            value={selectedArtifactId}
          >
            {!selectedArtifact && (
              <option value="" disabled>
                {catalogLoading
                  ? 'Loading model catalogue…'
                  : noCompatibleModels ? 'No local models' : 'Select model'}
              </option>
            )}
            {compatibleArtifacts.map((artifact) => (
              <option key={artifact.id} value={artifact.id}>
                {artifact.display_name}
              </option>
            ))}
          </select>
          {modelControlBusy && (
            <span className="runtime-model-loading-chip" role="status">
              <span className="runtime-model-spinner" aria-hidden="true" />
              {catalogLoading ? 'Loading models' : selectionStartsInstall ? 'Installing…' : 'Selecting…'}
            </span>
          )}
          {!modelControlBusy && installingArtifact && (
            <span className="runtime-model-loading-chip" role="status">
              <span className="runtime-model-spinner" aria-hidden="true" />
              {installState.label}
              {installState.percent !== null && (
                <progress
                  aria-label={`${installingArtifact.display_name} installation progress`}
                  max="100"
                  value={installState.percent}
                />
              )}
            </span>
          )}
        </div>
      ) : (
        settings.default_online_provider?.startsWith('geist-host-')
          ? <PairedModelPicker provider={settings.default_online_provider} model={model || ''} />
          : <span className="runtime-model" title={model}>{model || 'No model selected'}</span>
      )}
      {mode === 'local' && !modelControlBusy && selectedArtifact
        && !installingArtifact && selectedArtifact.status !== 'installed' && (
        <>
          <span
            className={selectedArtifact.status === 'failed'
              ? 'runtime-model-error'
              : 'runtime-model-state'}
            role="status"
          >
            {selectedArtifact.status === 'failed' ? 'Install failed' : 'Not installed'}
          </span>
          {(selectedArtifact.status === 'failed' || modelSaveError) && (
            <button
              className="button button-secondary button-small"
              onClick={() => void retryInstall(selectedArtifact)}
              type="button"
            >
              Retry
            </button>
          )}
        </>
      )}
      {mode === 'local' && (modelSaveError || selectedArtifact?.error) && (
        <span
          className="runtime-model-error"
          role="alert"
          title={modelSaveError ?? selectedArtifact?.error ?? undefined}
        >
          {modelSaveError ?? selectedArtifact?.error}
        </span>
      )}
      {mode === 'local' && artifactsError && (
        <>
          <span className="runtime-model-error" role="alert">Models unavailable</span>
          <button
            className="button button-secondary button-small"
            onClick={() => void refreshLocalArtifacts()}
            type="button"
          >
            Retry
          </button>
        </>
      )}
    </div>
  );
}

export default function AppShell({ children }: ShellProps): JSX.Element {
  const location = useLocation();
  const branding = useBranding();
  const productName = branding.productName ?? 'Geist';

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Primary">
        <NavLink to="/chat" className="brand-lockup" aria-label={`${productName} home`}>
          <BrandMark />
          <span className="brand-text">
            <span className="brand-name">{productName}</span>
            <span className="brand-subtitle">Private Local AI harness</span>
          </span>
        </NavLink>

        <nav className="primary-nav">
          {navItems.map((item) => (
            <NavLink
              key={item.path}
              to={item.path}
              className={({ isActive }) => `primary-nav-link${isActive ? ' active' : ''}`}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>
                <span className="nav-label">{item.name}</span>
                <span className="nav-description">{item.description}</span>
              </span>
            </NavLink>
          ))}
        </nav>

      </aside>

      <section className="workspace">
        <header className="topbar">
          <div className="agent-heading">
            <h1>{pageTitle(location.pathname)}</h1>
            <ProfileSwitcher />
          </div>
          <RuntimeSummary />
        </header>

        <main className="workspace-content">
          {children}
        </main>

        <footer className="statusbar">
          <span>Ready</span>
          <span>Local workspace</span>
        </footer>
      </section>
    </div>
  );
}
