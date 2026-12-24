import React, { useEffect, useRef, useState } from 'react';
import McpServersSection from './Components/McpServersSection';
import { useOptionalUserSettings } from './Hooks/useUserSettings';
import { acknowledgeModalBackdrop } from './Utils/modalFeedback';
import { createPortal } from 'react-dom';
import './Tools.css';

type ToolsTab = 'catalogue' | 'mcp';

interface ToolDefinition {
  name: string;
  description: string;
  input_schema: Record<string, unknown>;
  enabled: boolean;
  available?: boolean;
  user_disabled?: boolean;
  enabled_by_default: boolean;
  requires_approval: boolean;
  side_effect: string;
  source_adapter?: string | null;
  semantic_tags?: string[];
  configuration?: ToolConfiguration | null;
}

interface ToolConfiguration {
  kind: 'environment';
  provider: string;
  api_key_configured: boolean;
  base_url: string;
  model: string;
  environment_variables: {
    api_key: string;
    base_url: string;
    model: string;
  };
}

const toolCategory = (tool: ToolDefinition): string => {
  if (tool.name.startsWith('mcp.')) return 'MCP';
  if (tool.semantic_tags?.includes('image_generation')) return 'Image';
  if (tool.semantic_tags?.includes('public_retrieval')) return 'Public retrieval';
  if (tool.semantic_tags?.includes('local_retrieval')) return 'Local retrieval';
  return 'Action';
};

const toolStatus = (tool: ToolDefinition): { label: string; className: string; note: string } => {
  if (tool.user_disabled) {
    return {
      label: 'Disabled',
      className: 'tool-status-disabled',
      note: 'Turned off in your tool settings.',
    };
  }
  if (tool.enabled) {
    return { label: 'Available', className: 'tool-status-ready', note: 'Callable now.' };
  }
  if (tool.enabled_by_default) {
    return {
      label: 'Unavailable',
      className: 'tool-status-unavailable',
      note: 'Enabled by default, but a provider or local prerequisite is not configured.',
    };
  }
  return {
    label: 'Opt-in',
    className: 'tool-status-opt-in',
    note: 'Disabled by default and must be explicitly enabled in Geist configuration.',
  };
};

const Tools: React.FC = () => {
  const userSettings = useOptionalUserSettings();
  const [activeTab, setActiveTab] = useState<ToolsTab>(() => {
    const params = new URLSearchParams(window.location.search);
    return params.has('mcp_oauth') || params.get('tab') === 'mcp' ? 'mcp' : 'catalogue';
  });
  const [tools, setTools] = useState<ToolDefinition[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [togglingTool, setTogglingTool] = useState<string | null>(null);
  const [configurationTool, setConfigurationTool] = useState<ToolDefinition | null>(null);
  const closeConfigurationButton = useRef<HTMLButtonElement>(null);
  const configurationDialog = useRef<HTMLDivElement>(null);
  const configurationTrigger = useRef<HTMLButtonElement | null>(null);

  const loadTools = async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await fetch('/agent/tools');
      if (!response.ok) {
        throw new Error(`Tool catalogue request failed with status ${response.status}`);
      }
      const payload = await response.json();
      setTools(Array.isArray(payload?.tools) ? payload.tools : []);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'The tool catalogue could not be loaded.'
      );
    } finally {
      setLoading(false);
    }
  };

  const handleToggleTool = async (tool: ToolDefinition) => {
    const nextEnabled = Boolean(tool.user_disabled);
    try {
      setTogglingTool(tool.name);
      setError(null);
      const response = await fetch(`/agent/tools/${encodeURIComponent(tool.name)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: nextEnabled }),
      });
      if (!response.ok) {
        throw new Error(`Could not update ${tool.name} (status ${response.status})`);
      }
      const updated = await response.json();
      setTools((current) =>
        current.map((item) =>
          item.name === tool.name
            ? {
                ...item,
                enabled: Boolean(updated?.enabled),
                available:
                  typeof updated?.available === 'boolean' ? updated.available : item.available,
                user_disabled: Boolean(updated?.user_disabled),
              }
            : item,
        ),
      );
      if (userSettings?.refetch) {
        void userSettings.refetch();
      }
    } catch (toggleError) {
      setError(
        toggleError instanceof Error
          ? toggleError.message
          : `Could not update ${tool.name}.`,
      );
    } finally {
      setTogglingTool(null);
    }
  };

  useEffect(() => {
    void loadTools();
  }, []);

  useEffect(() => {
    if (!configurationTool) return undefined;
    const previouslyFocused = configurationTrigger.current
      ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null);
    closeConfigurationButton.current?.focus();
    const handleDialogKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setConfigurationTool(null);
        return;
      }
      if (event.key !== 'Tab') return;

      const focusableElements = Array.from(
        configurationDialog.current?.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
        ) ?? []
      );
      if (focusableElements.length === 0) return;

      const first = focusableElements[0];
      const last = focusableElements[focusableElements.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener('keydown', handleDialogKeyDown);
    return () => {
      window.removeEventListener('keydown', handleDialogKeyDown);
      if (previouslyFocused?.isConnected) previouslyFocused.focus();
    };
  }, [configurationTool]);

  return (
    <section className="tools-page page-surface">
      <header className="tools-page-header">
        <div>
          <p className="section-eyebrow">Capabilities</p>
          <h1>Tools</h1>
          <p>Inspect the tools available to Geist and configure external MCP servers.</p>
        </div>
        {activeTab === 'catalogue' && (
          <button className="button button-small" type="button" onClick={() => void loadTools()}>
            Refresh
          </button>
        )}
      </header>

      <div className="settings-tabs tools-tabs" role="tablist" aria-label="Tool sections">
        <button
          className={`settings-tab ${activeTab === 'catalogue' ? 'active' : ''}`}
          type="button"
          role="tab"
          aria-selected={activeTab === 'catalogue'}
          onClick={() => setActiveTab('catalogue')}
        >
          Tool catalogue
        </button>
        <button
          className={`settings-tab ${activeTab === 'mcp' ? 'active' : ''}`}
          type="button"
          role="tab"
          aria-selected={activeTab === 'mcp'}
          onClick={() => setActiveTab('mcp')}
        >
          MCP servers
        </button>
      </div>

      <div className="tools-scroll-region">
        {activeTab === 'catalogue' && (
          <div role="tabpanel">
            {error && <div className="notice notice-error">{error}</div>}
            {loading ? (
              <div className="empty-state">Loading tool catalogue...</div>
            ) : tools.length === 0 ? (
              <div className="empty-state">No tools are registered.</div>
            ) : (
              <>
                <div className="tool-status-legend" aria-label="Tool status guide">
                  <span><strong>Available</strong> callable now</span>
                  <span><strong>Disabled</strong> turned off by you</span>
                  <span><strong>Opt-in</strong> disabled by default</span>
                  <span><strong>Unavailable</strong> missing a provider or prerequisite</span>
                </div>
                <div className="tool-card-grid" data-testid="tool-catalogue">
                  {tools.map((tool) => {
                    const status = toolStatus(tool);
                    const canToggle = !tool.name.startsWith('mcp.')
                      && Boolean((tool.available ?? tool.enabled) || tool.user_disabled);
                    const isTurnedOn = !tool.user_disabled;
                    return (
                      <article className="tool-card" key={tool.name}>
                        <div className="tool-card-title-row">
                          <div>
                            <span className="tool-category">{toolCategory(tool)}</span>
                            <h3>{tool.name}</h3>
                          </div>
                          <div className="tool-card-controls">
                            <span className={`tool-status ${status.className}`} title={status.note}>
                              {status.label}
                            </span>
                            {canToggle && (
                              <button
                                type="button"
                                role="switch"
                                aria-checked={isTurnedOn}
                                aria-label={isTurnedOn ? `Disable ${tool.name}` : `Enable ${tool.name}`}
                                className={`tool-toggle-switch ${isTurnedOn ? 'active' : ''}`}
                                disabled={togglingTool === tool.name}
                                onClick={() => void handleToggleTool(tool)}
                              >
                                <span className="tool-toggle-knob" />
                              </button>
                            )}
                          </div>
                        </div>
                        <p>{tool.description}</p>
                        {!tool.enabled && <p className="tool-status-note">{status.note}</p>}
                        <div className="tool-meta-row">
                          <span>{tool.name.startsWith('mcp.') ? 'MCP' : 'Built in'}</span>
                          <span>{tool.side_effect.replace('_', ' ')}</span>
                          {tool.requires_approval && <span>Approval required</span>}
                        </div>
                        {tool.source_adapter && (
                          <p className="tool-source">Source: {tool.source_adapter}</p>
                        )}
                        {tool.configuration && (
                          <button
                            className="button button-secondary button-small tool-configure-button"
                            type="button"
                            onClick={(event) => {
                              configurationTrigger.current = event.currentTarget;
                              setConfigurationTool(tool);
                            }}
                          >
                            Configure
                          </button>
                        )}
                        <details>
                          <summary>Input schema</summary>
                          <pre>{JSON.stringify(tool.input_schema, null, 2)}</pre>
                        </details>
                      </article>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}

        {activeTab === 'mcp' && (
          <div className="tools-mcp-panel" role="tabpanel">
            <McpServersSection />
          </div>
        )}
      </div>

      {configurationTool?.configuration && createPortal(
        <div
          className="modal-backdrop"
          role="presentation"
          onPointerDown={acknowledgeModalBackdrop}
        >
          <div
            ref={configurationDialog}
            className="modal-panel tool-configuration-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="tool-configuration-title"
          >
            <div className="tool-configuration-heading">
              <div>
                <p className="section-eyebrow">Built-in tool</p>
                <h3 id="tool-configuration-title">Configure {configurationTool.name}</h3>
              </div>
              <button
                ref={closeConfigurationButton}
                className="button button-secondary button-small"
                type="button"
                onClick={() => setConfigurationTool(null)}
              >
                Close
              </button>
            </div>

            <p>
              Image generation is configured through Geist&apos;s process environment.
              Secret values are never returned to this page.
            </p>

            <div className="tool-configuration-fields">
              <label>
                <span>Provider</span>
                <input readOnly value={configurationTool.configuration.provider} />
              </label>
              <label>
                <span>API key</span>
                <input
                  readOnly
                  value={
                    configurationTool.configuration.api_key_configured
                      ? 'Configured'
                      : 'Not configured'
                  }
                />
                <small>{configurationTool.configuration.environment_variables.api_key}</small>
              </label>
              <label>
                <span>Base URL</span>
                <input readOnly value={configurationTool.configuration.base_url} />
                <small>
                  Override with {configurationTool.configuration.environment_variables.base_url}
                </small>
              </label>
              <label>
                <span>Model</span>
                <input readOnly value={configurationTool.configuration.model} />
                <small>
                  Override with {configurationTool.configuration.environment_variables.model}
                </small>
              </label>
            </div>

            {!configurationTool.configuration.api_key_configured && (
              <div className="notice tool-configuration-notice">
                Set {configurationTool.configuration.environment_variables.api_key} before
                starting Geist, then restart the app and refresh this catalogue.
              </div>
            )}
          </div>
        </div>,
        document.body,
      )}
    </section>
  );
};

export default Tools;
