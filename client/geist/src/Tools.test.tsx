import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import Tools from './Tools';
import { UserSettingsProvider } from './Hooks/useUserSettings';

const jsonResponse = (body: unknown, status = 200) =>
  Promise.resolve({
    ok: status < 400,
    status,
    json: () => Promise.resolve(body),
  } as Response);

describe('Tools', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.clearAllMocks();
  });

  it('shows the live tool catalogue and its schema', async () => {
    global.fetch = jest.fn(() => jsonResponse({
      tools: [
        {
          name: 'web.search',
          description: 'Search current public web information.',
          input_schema: { type: 'object', properties: { query: { type: 'string' } } },
          enabled: true,
          enabled_by_default: true,
          requires_approval: false,
          side_effect: 'read',
          source_adapter: 'SearchAdapter.search',
          semantic_tags: ['public_retrieval'],
        },
        {
          name: 'image.generate',
          description: 'Generate an image.',
          input_schema: { type: 'object', properties: {} },
          enabled: false,
          enabled_by_default: true,
          requires_approval: false,
          side_effect: 'external_write',
          semantic_tags: ['image_generation'],
          configuration: {
            kind: 'environment',
            provider: 'OpenAI-compatible image API',
            api_key_configured: false,
            base_url: 'https://api.openai.com/v1',
            model: 'gpt-image-1',
            environment_variables: {
              api_key: 'OPENAI_API_KEY',
              base_url: 'OPENAI_IMAGE_BASE_URL',
              model: 'OPENAI_IMAGE_MODEL',
            },
          },
        },
        {
          name: 'workspace.read_markdown',
          description: 'Read a Markdown file.',
          input_schema: { type: 'object', properties: {} },
          enabled: true,
          enabled_by_default: true,
          requires_approval: false,
          side_effect: 'read',
          semantic_tags: ['local_retrieval'],
        },
      ],
    })) as any;

    render(<Tools />);

    expect(await screen.findByRole('heading', { name: 'web.search' })).toBeInTheDocument();
    expect(screen.getAllByText('Available')).not.toHaveLength(0);
    expect(screen.getByText('Public retrieval')).toBeInTheDocument();
    expect(screen.getByText('Image')).toBeInTheDocument();
    expect(screen.getByText('Local retrieval')).toBeInTheDocument();
    expect(screen.getAllByText('Unavailable')).not.toHaveLength(0);
    expect(screen.getByText(/provider or local prerequisite is not configured/i)).toBeInTheDocument();
    fireEvent.click(screen.getAllByText('Input schema')[0]);
    expect(screen.getByText(/"query"/)).toBeInTheDocument();
  });

  it('shows redacted environment configuration for image generation', async () => {
    global.fetch = jest.fn(() => jsonResponse({
      tools: [
        {
          name: 'image.generate',
          description: 'Generate an image.',
          input_schema: { type: 'object', properties: {} },
          enabled: false,
          enabled_by_default: true,
          requires_approval: false,
          side_effect: 'external_write',
          semantic_tags: ['image_generation'],
          configuration: {
            kind: 'environment',
            provider: 'OpenAI-compatible image API',
            api_key_configured: false,
            base_url: 'https://api.openai.com/v1',
            model: 'gpt-image-1',
            environment_variables: {
              api_key: 'OPENAI_API_KEY',
              base_url: 'OPENAI_IMAGE_BASE_URL',
              model: 'OPENAI_IMAGE_MODEL',
            },
          },
        },
      ],
    })) as any;

    render(<Tools />);
    const configureButton = await screen.findByRole('button', { name: 'Configure' });
    fireEvent.click(configureButton);

    expect(screen.getByRole('dialog', { name: 'Configure image.generate' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Close' })).toHaveFocus();
    expect(screen.getByDisplayValue('OpenAI-compatible image API')).toBeInTheDocument();
    expect(screen.getByDisplayValue('Not configured')).toBeInTheDocument();
    expect(screen.getByDisplayValue('https://api.openai.com/v1')).toBeInTheDocument();
    expect(screen.getByDisplayValue('gpt-image-1')).toBeInTheDocument();
    expect(screen.getByText(/Set OPENAI_API_KEY before starting Geist/i)).toBeInTheDocument();

    screen.getByDisplayValue('gpt-image-1').focus();
    fireEvent.keyDown(window, { key: 'Tab' });
    expect(screen.getByRole('button', { name: 'Close' })).toHaveFocus();
    fireEvent.keyDown(window, { key: 'Tab', shiftKey: true });
    expect(screen.getByDisplayValue('gpt-image-1')).toHaveFocus();

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(configureButton).toHaveFocus();
  });

  it('opens MCP configuration from the top-level tab', async () => {
    global.fetch = jest.fn((url: string) => {
      if (url === '/agent/tools') return jsonResponse({ tools: [] });
      if (url === '/api/v1/mcp/servers') return jsonResponse([]);
      return jsonResponse({}, 404);
    }) as any;

    render(<Tools />);
    fireEvent.click(screen.getByRole('tab', { name: 'MCP servers' }));

    expect(await screen.findByText('No MCP servers configured yet.')).toBeInTheDocument();
    expect(screen.getByTestId('mcp-catalogue')).toHaveTextContent('Gmail');
    expect(screen.getByTestId('mcp-catalogue')).toHaveTextContent('Proton Mail');
  });

  it('toggles a built-in tool off and back on from the catalogue', async () => {
    const fetchMock = jest.fn((url: string, init?: RequestInit) => {
      if (url === '/agent/tools') {
        return jsonResponse({
          tools: [
            {
              name: 'terminal.run',
              description: 'Run commands in an isolated sandbox.',
              input_schema: { type: 'object', properties: {} },
              enabled: true,
              available: true,
              user_disabled: false,
              enabled_by_default: true,
              requires_approval: false,
              side_effect: 'process',
            },
          ],
        });
      }
      if (url === '/agent/tools/terminal.run' && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body));
        return jsonResponse({
          name: 'terminal.run',
          enabled: Boolean(body.enabled),
          available: true,
          user_disabled: !body.enabled,
        });
      }
      return jsonResponse({}, 404);
    });
    global.fetch = fetchMock as any;

    render(<Tools />);

    const disableSwitch = await screen.findByRole('switch', { name: 'Disable terminal.run' });
    expect(disableSwitch).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(disableSwitch);

    const enableSwitch = await screen.findByRole('switch', { name: 'Enable terminal.run' });
    expect(enableSwitch).toHaveAttribute('aria-checked', 'false');
    expect(screen.getAllByText('Disabled')).not.toHaveLength(0);
    expect(screen.getByText(/Turned off in your tool settings/i)).toBeInTheDocument();

    fireEvent.click(enableSwitch);
    const reenabledSwitch = await screen.findByRole('switch', { name: 'Disable terminal.run' });
    expect(reenabledSwitch).toHaveAttribute('aria-checked', 'true');
    expect(fetchMock).toHaveBeenCalledWith(
      '/agent/tools/terminal.run',
      expect.objectContaining({ method: 'PUT', body: JSON.stringify({ enabled: false }) }),
    );
    expect(fetchMock).toHaveBeenCalledWith(
      '/agent/tools/terminal.run',
      expect.objectContaining({ method: 'PUT', body: JSON.stringify({ enabled: true }) }),
    );
  });

  it('refetches user settings context after toggling a tool', async () => {
    let settingsFetchCount = 0;
    const fetchMock = jest.fn((url: string, init?: RequestInit) => {
      if (url === '/api/v1/user-settings/') {
        settingsFetchCount += 1;
        return jsonResponse({
          user_settings_id: 1,
          user_id: 1,
          agent_permissions: {
            mode: 'default',
            always_allow: [],
            disabled_tools: settingsFetchCount > 1 ? ['terminal.run'] : [],
          },
        });
      }
      if (url === '/agent/tools') {
        return jsonResponse({
          tools: [
            {
              name: 'terminal.run',
              description: 'Run commands in an isolated sandbox.',
              input_schema: { type: 'object', properties: {} },
              enabled: true,
              available: true,
              user_disabled: false,
              enabled_by_default: true,
              requires_approval: false,
              side_effect: 'process',
            },
          ],
        });
      }
      if (url === '/agent/tools/terminal.run' && init?.method === 'PUT') {
        return jsonResponse({
          name: 'terminal.run',
          enabled: false,
          available: true,
          user_disabled: true,
        });
      }
      return jsonResponse({}, 404);
    });
    global.fetch = fetchMock as any;

    render(
      <UserSettingsProvider>
        <Tools />
      </UserSettingsProvider>,
    );

    const disableSwitch = await screen.findByRole('switch', { name: 'Disable terminal.run' });
    await waitFor(() => expect(settingsFetchCount).toBe(1));
    fireEvent.click(disableSwitch);

    await screen.findByRole('switch', { name: 'Enable terminal.run' });
    await waitFor(() => expect(settingsFetchCount).toBe(2));
  });

  it('returns from OAuth directly to the MCP servers tab', async () => {
    window.history.replaceState(null, '', '/tools?mcp_oauth=connected');
    global.fetch = jest.fn((url: string) =>
      jsonResponse(url === '/agent/tools' ? { tools: [] } : []),
    ) as any;
    try {
      render(<Tools />);
      expect(await screen.findByText('No MCP servers configured yet.')).toBeInTheDocument();
      expect(screen.getByRole('tab', { name: 'MCP servers' })).toHaveAttribute(
        'aria-selected',
        'true',
      );
      expect(screen.getByRole('status')).toHaveTextContent('Account authorization completed');
    } finally {
      window.history.replaceState(null, '', '/tools');
    }
  });
});
