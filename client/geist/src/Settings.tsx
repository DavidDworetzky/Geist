import { MediaSettings, OnlineImageSetting } from './Media';
import React, { useCallback, useState, useEffect, useRef } from 'react';
import { useLocation } from 'react-router-dom';
import './Settings.css';
import { useUserSettings, UserSettingsUpdate } from './Hooks/useUserSettings';
import AgentConfigSection from './Components/AgentConfigSection';
import ProviderCredentialsSection from './Components/ProviderCredentialsSection';
import { LLAMA_COMPUTE_VALIDATION_MESSAGE_ID } from './Components/LlamaComputeSection';
import GenerationParamsSection from './Components/GenerationParamsSection';
import RAGSettingsSection from './Components/RAGSettingsSection';
import SecuritySettingsSection from './Components/SecuritySettingsSection';
import AgentPermissionsSection from './Components/AgentPermissionsSection';
import PrivacySettingsSection from './Components/PrivacySettingsSection';
import RecallSettingsSection from './Components/RecallSettingsSection';
import RoutinesSection from './Components/RoutinesSection';
import UIPreferencesSection from './Components/UIPreferencesSection';
import SettingsSelect from './Components/SettingsSelect';
import SettingsToggle from './Components/SettingsToggle';
import AboutSection from './Components/AboutSection';
import useOverflowObserver from './Hooks/useOverflowObserver';
import {
  useGeistPluginDiagnostics,
  useHostDevelopmentEnabled,
} from './plugins/runtime';

type Tab = 'general' | 'models' | 'generation' | 'rag' | 'security' | 'permissions' | 'privacy' | 'routines' | 'ui' | 'developer' | 'about';

const agentTypeOptions = [
  { value: 'local', label: 'Local' },
  { value: 'online', label: 'Online' }
];

const SETTINGS_LLAMA_COMPUTE_VALIDATION_MESSAGE_ID = 'settings-llama-compute-validation';

const llamaComputeSelectionSignature = (value: any): string => JSON.stringify([
  value?.llama_backend ?? null,
  [...(value?.llama_gpu_device_ids ?? [])].sort(),
]);

const fallbackLlamaComputeValidity = (value: any): boolean => {
  const deviceIds = value?.llama_gpu_device_ids ?? [];
  return value?.llama_backend !== 'gpu'
    || (deviceIds.length > 0 && new Set(deviceIds).size === deviceIds.length);
};

const Settings: React.FC = () => {
  const location = useLocation();
  const { settings, loading, error, updateSettings, resetSettings, refetch } = useUserSettings();
  const [activeTab, setActiveTab] = useState<Tab>(
    () => location.hash === '#models' ? 'models' : location.hash === '#routines' ? 'routines' : 'general',
  );
  useEffect(() => {
    if (location.hash === '#models') setActiveTab('models');
    if (location.hash === '#routines') setActiveTab('routines');
  }, [location.hash]);
  const [dirtyKeys, setDirtyKeys] = useState<Set<string>>(() => new Set());
  const [localSettings, setLocalSettings] = useState<any>(null);
  const [saveStatus, setSaveStatus] = useState<'idle' | 'saving' | 'success' | 'error'>('idle');
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [llamaComputeValidityBySignature, setLlamaComputeValidityBySignature] = useState(
    () => new Map<string, boolean>(),
  );
  const [pendingLlamaComputeValidity, setPendingLlamaComputeValidity] = useState<{
    signature: string;
    valid: boolean;
    validationError: string | null;
  } | null>(null);
  const refreshedOnMount = useRef(false);
  const mounted = useRef(true);
  const [refreshingOnMount, setRefreshingOnMount] = useState(true);
  const [mountRefreshSettled, setMountRefreshSettled] = useState(false);
  const lastMergedSettings = useRef<any>(null);
  const hasUnsavedChanges = dirtyKeys.size > 0;
  const llamaComputeDirty = dirtyKeys.has('llama_backend')
    || dirtyKeys.has('llama_gpu_device_ids');
  const hostDevelopmentEnabled = useHostDevelopmentEnabled();
  const pluginDiagnostics = useGeistPluginDiagnostics();
  const llamaComputeSignature = llamaComputeSelectionSignature(localSettings);
  const cachedLlamaComputeValidity = llamaComputeValidityBySignature.get(llamaComputeSignature);
  const pendingCurrentLlamaComputeValidity = (
    pendingLlamaComputeValidity?.signature === llamaComputeSignature
      ? pendingLlamaComputeValidity
      : undefined
  );
  const llamaComputeValidationError = pendingCurrentLlamaComputeValidity?.validationError
    ?? null;
  const llamaComputeValid = llamaComputeValidationError
    ? false
    : cachedLlamaComputeValidity
      ?? pendingCurrentLlamaComputeValidity?.valid
      ?? fallbackLlamaComputeValidity(localSettings);
  const llamaComputeSaveBlocked = llamaComputeDirty && !llamaComputeValid;
  const [modelView, setModelView] = useState<'local' | 'online'>();
  const modelSource = modelView ?? localSettings?.default_agent_type;
  const llamaComputeSectionMounted = activeTab === 'models' && modelSource === 'local';
  const handleLlamaComputeValidityChange = useCallback((
    valid: boolean,
    settled: boolean,
    validationError: string | null,
  ) => {
    if (!settled) {
      setPendingLlamaComputeValidity({
        signature: llamaComputeSignature,
        valid,
        validationError,
      });
      return;
    }
    setLlamaComputeValidityBySignature(current => {
      if (current.get(llamaComputeSignature) === valid) {
        return current;
      }
      const next = new Map(current);
      next.set(llamaComputeSignature, valid);
      return next;
    });
    setPendingLlamaComputeValidity(current => (
      current?.signature === llamaComputeSignature ? null : current
    ));
  }, [llamaComputeSignature]);
  const {
    ref: settingsScrollRef,
    hasOverflow: hasSettingsScrollbar,
  } = useOverflowObserver<HTMLDivElement>(Boolean(localSettings));

  useEffect(() => {
    if (!settings) return;
    if (lastMergedSettings.current === settings) {
      if (dirtyKeys.size === 0) {
        setLocalSettings(settings);
      }
      return;
    }
    lastMergedSettings.current = settings;
    setLocalSettings((current: any) => {
      if (!current) return settings;
      const merged = { ...current, ...settings };
      dirtyKeys.forEach(key => {
        merged[key] = current[key];
      });
      return merged;
    });
  }, [settings, dirtyKeys]);

  useEffect(() => {
    if (mountRefreshSettled) {
      setRefreshingOnMount(false);
    }
  }, [mountRefreshSettled]);

  useEffect(() => {
    if (loading || refreshedOnMount.current) {
      return;
    }
    refreshedOnMount.current = true;
    if (!settings) {
      setMountRefreshSettled(true);
      return;
    }
    void refetch().finally(() => {
      if (mounted.current) {
        setMountRefreshSettled(true);
      }
    });
  }, [loading, refetch, settings]);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    if (!hostDevelopmentEnabled && activeTab === 'developer') {
      setActiveTab('general');
    }
  }, [activeTab, hostDevelopmentEnabled]);

  useEffect(() => {
    if (!llamaComputeSectionMounted) {
      setPendingLlamaComputeValidity(current => (
        current?.validationError ? current : null
      ));
    }
  }, [llamaComputeSectionMounted]);

  const updateLocalSetting = (key: string, value: any) => {
    setLocalSettings((prev: any) => ({
      ...prev,
      [key]: value
    }));
    setDirtyKeys(previous => {
      const next = new Set(previous);
      next.add(key);
      return next;
    });
    setSaveStatus('idle');
  };

  const updateUiPreference = (key: string, value: any) => {
    updateLocalSetting('ui_preferences', {
      ...(localSettings?.ui_preferences || {}),
      [key]: value
    });
  };

  const handleSave = async () => {
    if (refreshingOnMount || !localSettings) return;
    if (llamaComputeSaveBlocked) {
      setSaveStatus('error');
      setStatusMessage(
        llamaComputeValidationError
        || 'Resolve the GPU device selection before saving.',
      );
      return;
    }

    try {
      setSaveStatus('saving');
      setStatusMessage('');

      const updates: UserSettingsUpdate = {
        default_agent_type: localSettings.default_agent_type,
        default_local_model: localSettings.default_local_model,
        default_local_artifact_id: localSettings.default_local_artifact_id,
        ...(dirtyKeys.has('image_model') ? {image_model: localSettings.image_model} : {}),
        ...(dirtyKeys.has('video_model') ? {video_model: localSettings.video_model} : {}),
        ...(dirtyKeys.has('llama_backend')
          ? { llama_backend: localSettings.llama_backend }
          : {}),
        ...(dirtyKeys.has('llama_gpu_device_ids')
          ? { llama_gpu_device_ids: localSettings.llama_gpu_device_ids }
          : {}),
        ...(dirtyKeys.has('llama_allow_system_ram')
          ? { llama_allow_system_ram: Boolean(localSettings.llama_allow_system_ram) }
          : {}),
        default_online_model: localSettings.default_online_model,
        default_online_provider: localSettings.default_online_provider,
        default_file_archives: localSettings.default_file_archives,
        enable_rag_by_default: localSettings.enable_rag_by_default,
        agentic_mode_enabled: localSettings.agentic_mode_enabled,
        default_max_tokens: localSettings.default_max_tokens,
        default_temperature: localSettings.default_temperature,
        default_top_p: localSettings.default_top_p,
        default_frequency_penalty: localSettings.default_frequency_penalty,
        default_presence_penalty: localSettings.default_presence_penalty,
        backup_providers: localSettings.backup_providers,
        ui_preferences: localSettings.ui_preferences,
        ...(dirtyKeys.has('agent_permissions')
          ? {
              agent_permissions: {
                mode: localSettings.agent_permissions.mode,
                always_allow: localSettings.agent_permissions.always_allow,
              },
            }
          : {}),
        ...(dirtyKeys.has('privacy_mode')
          ? { privacy_mode: localSettings.privacy_mode }
          : {})
      };

      await updateSettings(updates);
      setDirtyKeys(new Set());
      setSaveStatus('success');
      setStatusMessage('Settings saved successfully.');

      setTimeout(() => {
        setSaveStatus('idle');
        setStatusMessage('');
      }, 3000);
    } catch (err) {
      setSaveStatus('error');
      setStatusMessage(err instanceof Error ? err.message : 'Failed to save settings');
    }
  };

  const handleCancel = () => {
    if (settings) {
      setLocalSettings(settings);
      setDirtyKeys(new Set());
      setSaveStatus('idle');
      setStatusMessage('');
    }
  };

  const handleReset = async () => {
    if (refreshingOnMount) return;
    if (!window.confirm('Are you sure you want to reset all settings to their default values? This cannot be undone.')) {
      return;
    }

    try {
      setSaveStatus('saving');
      setStatusMessage('');
      await resetSettings();
      setDirtyKeys(new Set());
      setLlamaComputeValidityBySignature(new Map());
      setPendingLlamaComputeValidity(null);
      setSaveStatus('success');
      setStatusMessage('Settings reset to defaults successfully.');

      setTimeout(() => {
        setSaveStatus('idle');
        setStatusMessage('');
      }, 3000);
    } catch (err) {
      setSaveStatus('error');
      setStatusMessage(err instanceof Error ? err.message : 'Failed to reset settings');
    }
  };

  const tabs = [
    { id: 'general' as Tab, label: 'General' },
    { id: 'models' as Tab, label: 'Models and Providers' },
    { id: 'generation' as Tab, label: 'Generation' },
    { id: 'rag' as Tab, label: 'Files and RAG' },
    { id: 'security' as Tab, label: 'Security' },
    { id: 'permissions' as Tab, label: 'Permissions' },
    { id: 'privacy' as Tab, label: 'Privacy & Data Protection' },
    { id: 'routines' as Tab, label: 'Routines' },
    { id: 'ui' as Tab, label: 'Appearance' },
    ...(hostDevelopmentEnabled
      ? [{ id: 'developer' as Tab, label: 'Developer' }]
      : []),
    { id: 'about' as Tab, label: 'About' }
  ];

  if (loading && !localSettings) {
    return (
      <div className="settings-page page-surface page-surface-centered">
        <div className="empty-state">Loading settings...</div>
      </div>
    );
  }

  if (error && !localSettings) {
    return (
      <div className="settings-page page-surface">
        <div className="notice notice-error">Error loading settings: {error}</div>
        <button className="button" onClick={() => refetch()}>
          Retry
        </button>
      </div>
    );
  }

  if (!localSettings) {
    return null;
  }

  return (
    <div className={`settings-page page-surface settings-page-interactive${activeTab === 'about' ? ' settings-page-about' : ''}${activeTab === 'routines' ? ' settings-page-routines' : ''}${hasSettingsScrollbar ? ' settings-scrollbar-visible' : ''}`}>
      <div className="settings-scroll-region" ref={settingsScrollRef}>
        <header className="settings-header">
          <div>
            <p className="section-eyebrow">Workspace</p>
            <h1>Settings</h1>
          </div>
          {hasUnsavedChanges && <span className="unsaved-pill">Unsaved Changes</span>}
        </header>

        {statusMessage && (
          <div className={`notice ${saveStatus === 'success' ? 'notice-success' : 'notice-error'} settings-status-message`}>
            <span>{statusMessage}</span>
            <button className="icon-action" type="button" onClick={() => setStatusMessage('')} aria-label="Dismiss status">
              X
            </button>
          </div>
        )}

        <div className="settings-tabs" role="tablist" aria-label="Settings sections">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`settings-tab ${activeTab === tab.id ? 'active' : ''}`}
              role="tab"
              aria-selected={activeTab === tab.id}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {refreshingOnMount && activeTab !== 'routines' && (
          <p className="settings-description settings-refresh-status" role="status">
            Refreshing settings… You can keep editing. Save and Reset will be available when refresh finishes.
          </p>
        )}

        <fieldset
          className="settings-tab-panel"
          aria-busy={refreshingOnMount}
          aria-label="Settings controls"
        >
          {activeTab === 'general' && (
            <section className="settings-section">
              <header className="settings-section-header">
                <h3>General</h3>
                <p>Choose the default runtime mode for new conversations.</p>
              </header>
              <SettingsToggle
                label="Agentic Mode"
                checked={localSettings.agentic_mode_enabled !== false}
                onChange={(value) => updateLocalSetting('agentic_mode_enabled', value)}
                description="With a tool-capable model, plan as needed and keep working until done, waiting for your input, or paused at the execution budget."
              />
              <SettingsSelect
                label="Default Agent Type"
                value={localSettings.default_agent_type}
                options={agentTypeOptions}
                onChange={(value) => updateLocalSetting('default_agent_type', value)}
                description="Choose whether Geist runs inference locally or through an online API."
              />
              <SettingsToggle
                label="Intent Router"
                checked={localSettings.ui_preferences?.intentRouterEnabled === true}
                onChange={(value) => updateUiPreference('intentRouterEnabled', value)}
                description="Off by default. Enable an extra model pass to select a focused tool catalog for each turn. When off, the full enabled catalog is available."
              />
            </section>
          )}

          {activeTab === 'models' && (
            <>
              <div className="settings-tabs models-tabs" role="group" aria-label="Model location">
                {(['local', 'online'] as const).map(source => (
                  <button type="button" key={source}
                    className={modelSource === source ? 'settings-tab active' : 'settings-tab'}
                    aria-pressed={modelSource === source}
                    onClick={() => setModelView(source)}>
                    {source === 'local' ? 'Local' : 'Online'}
                  </button>
                ))}
              </div>
              <AgentConfigSection
                agentType={modelSource}
                localModel={localSettings.default_local_model}
                onlineProvider={localSettings.default_online_provider}
                onlineModel={localSettings.default_online_model}
                llamaBackend={localSettings.llama_backend}
                llamaGpuDeviceIds={localSettings.llama_gpu_device_ids}
                llamaAllowSystemRam={Boolean(localSettings.llama_allow_system_ram)}
                onOnlineProviderChange={(value) => {
                  updateLocalSetting('default_online_provider', value);
                  if (localSettings.default_agent_type !== 'online') {
                    updateLocalSetting('default_agent_type', 'online');
                  }
                }}
                onOnlineModelChange={(value) => {
                  updateLocalSetting('default_online_model', value);
                  if (localSettings.default_agent_type !== 'online') {
                    updateLocalSetting('default_agent_type', 'online');
                  }
                }}
                onLlamaBackendChange={(value) => updateLocalSetting('llama_backend', value)}
                onLlamaGpuDeviceIdsChange={(value) => updateLocalSetting('llama_gpu_device_ids', value)}
                onLlamaAllowSystemRamChange={(value) => updateLocalSetting('llama_allow_system_ram', value)}
                onLlamaComputeValidityChange={handleLlamaComputeValidityChange}
              />
              {modelSource === 'local' ? (
                <MediaSettings defaults={localSettings} change={updateLocalSetting} />
              ) : (
                <>
                  <OnlineImageSetting current={localSettings.image_model}
                    disabled={localSettings.privacy_mode === 'local_only'}
                    change={value => updateLocalSetting('image_model', value)} />
                  <ProviderCredentialsSection />
                </>
              )}
            </>
          )}

          {activeTab === 'generation' && (
            <GenerationParamsSection
              temperature={localSettings.default_temperature}
              maxTokens={localSettings.default_max_tokens}
              topP={localSettings.default_top_p}
              frequencyPenalty={localSettings.default_frequency_penalty}
              presencePenalty={localSettings.default_presence_penalty}
              onTemperatureChange={(value) => updateLocalSetting('default_temperature', value)}
              onMaxTokensChange={(value) => updateLocalSetting('default_max_tokens', value)}
              onTopPChange={(value) => updateLocalSetting('default_top_p', value)}
              onFrequencyPenaltyChange={(value) => updateLocalSetting('default_frequency_penalty', value)}
              onPresencePenaltyChange={(value) => updateLocalSetting('default_presence_penalty', value)}
            />
          )}

          {activeTab === 'rag' && (
            <RAGSettingsSection
              enableRagByDefault={localSettings.enable_rag_by_default}
              defaultFileArchives={localSettings.default_file_archives}
              onEnableRagChange={(value) => updateLocalSetting('enable_rag_by_default', value)}
              onFileArchivesChange={(value) => updateLocalSetting('default_file_archives', value)}
            />
          )}

          {activeTab === 'permissions' && (
            <AgentPermissionsSection
              agentPermissions={localSettings.agent_permissions}
              onChange={(value) => updateLocalSetting('agent_permissions', value)}
            />
          )}

          {activeTab === 'privacy' && (
            <PrivacySettingsSection
              privacyMode={localSettings.privacy_mode || 'standard'}
              onChange={(mode) => {
                updateLocalSetting('privacy_mode', mode);
                if (mode === 'local_only' && localSettings.default_agent_type !== 'local') {
                  updateLocalSetting('default_agent_type', 'local');
                }
              }}
            />
          )}

          {activeTab === 'privacy' && <RecallSettingsSection />}

          {activeTab === 'routines' && <RoutinesSection />}

          {activeTab === 'security' && <SecuritySettingsSection />}

          {activeTab === 'ui' && (
            <UIPreferencesSection
              uiPreferences={localSettings.ui_preferences}
              onUiPreferencesChange={(value) => updateLocalSetting('ui_preferences', value)}
            />
          )}

          {hostDevelopmentEnabled && activeTab === 'developer' && (
            <section className="settings-section">
              <header className="settings-section-header">
                <h3>Developer</h3>
                <p>Inspect host integration and plugins active in this page.</p>
              </header>
              <div className="settings-readonly-grid">
                <div className="settings-readonly-item">
                  <span className="settings-label">Branding Source</span>
                  <span className="settings-description">Host override with neutral fallback</span>
                </div>
                <div className="settings-readonly-item">
                  <span className="settings-label">Theme Contract</span>
                  <span className="settings-description">Semantic CSS variables</span>
                </div>
              </div>
              <div className="settings-subsection-header">
                <div>
                  <h4>Active Plugins</h4>
                  <p className="settings-description">
                    Full-trust host plugins registered with host API 1.
                  </p>
                </div>
                <span className="settings-value-pill">{pluginDiagnostics.length}</span>
              </div>
              {pluginDiagnostics.length === 0 ? (
                <p className="settings-description">No host plugins are active.</p>
              ) : (
                <div className="plugin-diagnostic-list">
                  {pluginDiagnostics.map((plugin) => {
                    const mountedCount = plugin.contributions.filter(
                      (contribution) => contribution.mounted
                    ).length;
                    return (
                      <article className="plugin-diagnostic-item" key={plugin.id}>
                        <div>
                          <span className="settings-label">{plugin.name}</span>
                          <span className="settings-description plugin-diagnostic-id">
                            {plugin.provider} - {plugin.id} v{plugin.version} - API {plugin.apiVersion}
                          </span>
                        </div>
                        <div className="plugin-diagnostic-summary">
                          <span className={`plugin-status plugin-status-${plugin.status}`}>
                            {plugin.status}
                          </span>
                          <span className="settings-description">
                            {mountedCount}/{plugin.contributions.length} mounted
                          </span>
                        </div>
                        <p className={`settings-description${plugin.lastError ? ' plugin-diagnostic-error' : ''}`}>
                          Last error: {plugin.lastError ?? 'None'}
                        </p>
                      </article>
                    );
                  })}
                </div>
              )}
            </section>
          )}

          {activeTab === 'about' && <AboutSection />}
        </fieldset>
      </div>

      {activeTab !== 'about' && activeTab !== 'routines' && (
        <footer className="settings-actions" aria-label="Settings actions">
          {llamaComputeSaveBlocked && !llamaComputeSectionMounted && (
            <span
              id={SETTINGS_LLAMA_COMPUTE_VALIDATION_MESSAGE_ID}
              className="settings-description settings-action-validation"
              role="alert"
            >
              {llamaComputeValidationError
                || 'Resolve the GPU device selection before saving.'}
            </span>
          )}
          <button className="button button-danger" onClick={handleReset} disabled={refreshingOnMount || saveStatus === 'saving'}>
            Reset to Defaults
          </button>
          <button className="button button-secondary" onClick={handleCancel} disabled={!hasUnsavedChanges || saveStatus === 'saving'}>
            Cancel
          </button>
          <button
            className="button"
            onClick={handleSave}
            disabled={refreshingOnMount || !hasUnsavedChanges || saveStatus === 'saving' || llamaComputeSaveBlocked}
            aria-describedby={llamaComputeSaveBlocked
              ? (llamaComputeSectionMounted
                ? LLAMA_COMPUTE_VALIDATION_MESSAGE_ID
                : SETTINGS_LLAMA_COMPUTE_VALIDATION_MESSAGE_ID)
              : undefined}
          >
            {saveStatus === 'saving' ? 'Saving...' : 'Save Changes'}
          </button>
        </footer>
      )}
    </div>
  );
};

export default Settings;
