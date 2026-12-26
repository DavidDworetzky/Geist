import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import McpServersSection from '../McpServersSection';

const stdioServer = {
  mcp_server_id: 1,
  workspace_id: 1,
  name: 'filesystem',
  transport: 'stdio',
  command: 'npx',
  args: ['-y', '@modelcontextprotocol/server-filesystem'],
  env: {},
  working_directory: null,
  url: null,
  headers: {},
  connector_kind: 'custom',
  account_label: null,
  trusted: false,
  security_required: false,
  recipient_allowlist: [],
  max_writes_per_hour: 20,
  enabled: true,
  timeout_seconds: 30,
  create_date: '2026-07-28T00:00:00Z',
  update_date: '2026-07-28T00:00:00Z',
};

const jsonResponse = (body: any, status = 200) =>
  Promise.resolve({
    ok: status < 400,
    status,
    json: () => Promise.resolve(body),
  } as Response);

describe('McpServersSection', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.clearAllMocks();
  });

  it('renders the configured servers returned by the API', async () => {
    global.fetch = jest.fn(() => jsonResponse([stdioServer])) as any;

    render(<McpServersSection />);

    expect(await screen.findByText('filesystem')).toBeInTheDocument();
    expect(
      screen.getByText('npx -y @modelcontextprotocol/server-filesystem')
    ).toBeInTheDocument();
    expect(global.fetch).toHaveBeenCalledWith('/api/v1/mcp/servers');
  });

  it('shows an empty state when no servers are configured', async () => {
    global.fetch = jest.fn(() => jsonResponse([])) as any;

    render(<McpServersSection />);

    expect(await screen.findByText('No MCP servers configured yet.')).toBeInTheDocument();
  });

  it('opens the managed Playwright reader without registering or installing a server', async () => {
    global.fetch = jest.fn(() => jsonResponse([])) as any;
    render(<McpServersSection />);
    await screen.findByText('No MCP servers configured yet.');
    expect(screen.getByRole('link', { name: 'Open browser sessions' }))
      .toHaveAttribute('href', '/agents#browser');
    expect(screen.queryByRole('button', { name: 'Configure Playwright' })).toBeNull();
    expect(screen.getByTestId('mcp-catalogue')).not.toHaveTextContent('@playwright/mcp@latest');
    expect(global.fetch).not.toHaveBeenCalledWith(expect.anything(), expect.objectContaining({
      method: expect.stringMatching(/POST|PUT|PATCH|DELETE/i),
    }));
  });

  it('prefills Gmail and Proton Mail from the starter catalogue', async () => {
    global.fetch = jest.fn(() => jsonResponse([])) as any;

    render(<McpServersSection />);
    await screen.findByText('No MCP servers configured yet.');

    const catalogue = screen.getByTestId('mcp-catalogue');
    expect(catalogue).toHaveTextContent('Gmail');
    expect(catalogue).toHaveTextContent('Google Workspace Mail');
    expect(catalogue).toHaveTextContent('Outlook / Microsoft 365');
    expect(catalogue).toHaveTextContent('Proton Mail');

    fireEvent.click(screen.getByRole('button', { name: 'Configure Gmail' }));

    expect(screen.getByTestId('mcp-profile-summary')).toHaveTextContent(
      'Google OAuth 2.0 delegated authorization'
    );
    expect(screen.getByLabelText('Name')).toHaveValue('gmail');
    expect(screen.getByLabelText('Name')).toHaveFocus();
    expect(screen.getByLabelText('Server URL')).toHaveValue(
      'https://gmailmcp.googleapis.com/mcp/v1'
    );

    fireEvent.click(screen.getByText('Cancel'));
    fireEvent.click(screen.getByRole('button', { name: 'Configure Proton Mail' }));
    expect(screen.getByLabelText('Name')).toHaveValue('proton-mail');
    expect(screen.queryByLabelText('Command')).not.toBeInTheDocument();
    expect(screen.getByLabelText('Bridge password')).toHaveValue('');
  });

  it('creates a server through the form', async () => {
    const fetchMock = jest.fn((url: string, options?: RequestInit) => {
      if (url === '/api/v1/mcp/servers' && options?.method === 'POST') {
        return jsonResponse({ ...stdioServer, mcp_server_id: 2, name: 'my-server' }, 201);
      }
      return jsonResponse([]);
    });
    global.fetch = fetchMock as any;

    render(<McpServersSection />);
    await screen.findByText('No MCP servers configured yet.');

    fireEvent.click(screen.getByText('Add MCP Server'));
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'my-server' } });
    fireEvent.change(screen.getByLabelText('Command'), { target: { value: 'npx' } });
    fireEvent.click(screen.getByText('Add Server'));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/v1/mcp/servers',
        expect.objectContaining({ method: 'POST' })
      );
    });
    await waitFor(() => {
      expect(
        screen.queryByRole('heading', { name: 'Add MCP Server' })
      ).not.toBeInTheDocument();
    });
    const [, options] = fetchMock.mock.calls.find(
      ([url, opts]: [string, RequestInit?]) => opts?.method === 'POST'
    )!;
    expect(JSON.parse((options as RequestInit).body as string)).toMatchObject({
      name: 'my-server',
      transport: 'stdio',
      command: 'npx',
    });
  });

  it('edits an already configured catalogue server instead of creating a duplicate', async () => {
    const gmailServer = {
      ...stdioServer,
      mcp_server_id: 2,
      name: 'gmail',
      transport: 'http' as const,
      command: null,
      args: [],
      url: 'https://gmailmcp.googleapis.com/mcp/v1',
      enabled: false,
    };
    const fetchMock = jest.fn((url: string, options?: RequestInit) => {
      if (url.endsWith('/oauth')) {
        return jsonResponse({ providers: [], provider: 'google', status: 'connected' });
      }
      if (url === '/api/v1/mcp/servers/2' && options?.method === 'PUT') {
        return jsonResponse(gmailServer);
      }
      return jsonResponse([gmailServer]);
    });
    global.fetch = fetchMock as any;

    render(<McpServersSection />);

    const editButton = await screen.findByRole('button', { name: 'Edit Gmail' });
    await screen.findByText('Account connected. Test the server before enabling its tools.');
    expect(screen.getByText('Configured')).toBeInTheDocument();
    fireEvent.click(editButton);
    expect(screen.getByRole('heading', { name: 'Edit MCP Server' })).toBeInTheDocument();
    expect(screen.getByLabelText('Name')).toHaveValue('gmail');
    expect(screen.getByTestId('mcp-profile-summary')).toHaveTextContent(
      'Google OAuth 2.0 delegated authorization'
    );

    fireEvent.click(screen.getByText('Save Server'));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/v1/mcp/servers/2',
        expect.objectContaining({ method: 'PUT' })
      );
    });
    expect(fetchMock.mock.calls.some(([, options]) => options?.method === 'POST')).toBe(false);
    await waitFor(() => {
      expect(screen.queryByRole('heading', { name: 'Edit MCP Server' })).not.toBeInTheDocument();
    });
  });

  it.each(['custom'])('edits an existing %s server without changing its connector kind', async (kind) => {
    let server = { ...stdioServer, connector_kind: kind };
    const fetchMock = jest.fn((url: string, options?: RequestInit) => {
      if (url.endsWith('/email-connectors/profiles')) return jsonResponse([]);
      if (options?.method === 'PUT') {
        const body = JSON.parse(options.body as string);
        if ('connector_kind' in body) return jsonResponse({ detail: 'Extra inputs are not permitted' }, 422);
        server = { ...server, ...body };
        return jsonResponse(server);
      }
      return jsonResponse([server]);
    });
    global.fetch = fetchMock as any;
    render(<McpServersSection />);
    await screen.findByText('filesystem');
    fireEvent.click(screen.getByText('Edit'));
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'updated-server' } });
    fireEvent.click(screen.getByText('Save Server'));
    expect(await screen.findByText('updated-server')).toBeInTheDocument();
    const [, options] = fetchMock.mock.calls.find(([, opts]) => opts?.method === 'PUT')!;
    const payload = JSON.parse(options!.body as string);
    expect(payload).not.toHaveProperty('connector_kind');
    expect(payload.name).toBe('updated-server');
  });

  it('edits a managed Proton server with saved credentials and supports dry-run testing', async () => {
    const managedProton = {
      ...stdioServer,
      mcp_server_id: 9,
      name: 'proton-mail',
      connector_kind: 'proton',
      account_label: 'me@example.test',
      managed_email: {
        host: '127.0.0.1',
        imap_port: 1143,
        smtp_port: 1025,
        imap_security: 'starttls',
        smtp_security: 'starttls',
        username: 'me@example.test',
        sender: 'me@example.test',
        certificate: 'synthetic-cert',
      },
    };
    const fetchMock = jest.fn((url: string, options?: RequestInit) => {
      if (url.endsWith('/email-connectors/profiles')) return jsonResponse([]);
      if (url === '/api/v1/mcp/proton-bridge/9/test' && options?.method === 'POST') {
        return jsonResponse({ ok: true });
      }
      if (url === '/api/v1/mcp/proton-bridge/9' && options?.method === 'PUT') {
        return jsonResponse(managedProton);
      }
      return jsonResponse([managedProton]);
    });
    global.fetch = fetchMock as any;
    render(<McpServersSection />);
    await screen.findByText('proton-mail');
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    const testButton = screen.getByRole('button', { name: 'Test connection' });
    expect(testButton).toBeEnabled();
    fireEvent.click(testButton);
    expect(await screen.findByRole('status')).toHaveTextContent('No email was sent');
    fireEvent.submit(screen.getByRole('form', { name: 'Proton Bridge connection' }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/v1/mcp/proton-bridge/9',
        expect.objectContaining({ method: 'PUT' })
      );
    });
    const [, putOptions] = fetchMock.mock.calls.find(
      ([url, opts]: [string, RequestInit?]) =>
        url === '/api/v1/mcp/proton-bridge/9' && opts?.method === 'PUT'
    )!;
    expect(JSON.parse((putOptions as RequestInit).body as string).password).toBeNull();
  });

  it('explains migration to the bundled connector when editing a legacy Proton server', async () => {
    const legacyProton = {
      ...stdioServer,
      mcp_server_id: 10,
      name: 'legacy-proton',
      connector_kind: 'proton',
      managed_email: null,
    };
    global.fetch = jest.fn((url: string) =>
      url.endsWith('/email-connectors/profiles') ? jsonResponse([]) : jsonResponse([legacyProton])
    ) as any;
    render(<McpServersSection />);
    await screen.findByText('legacy-proton');
    fireEvent.click(screen.getByText('Edit'));
    expect(screen.getByText(/switch this legacy Proton connector/i)).toBeInTheDocument();
    expect(screen.getByLabelText('Bridge password')).toBeRequired();
  });

  it('requires a command before submitting a stdio server', async () => {
    global.fetch = jest.fn(() => jsonResponse([])) as any;

    render(<McpServersSection />);
    await screen.findByText('No MCP servers configured yet.');

    fireEvent.click(screen.getByText('Add MCP Server'));
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'my-server' } });
    fireEvent.click(screen.getByText('Add Server'));

    expect(await screen.findByText('Local servers require a command')).toBeInTheDocument();
    expect(global.fetch).toHaveBeenCalledTimes(2); // servers and connector profiles
  });

  it('creates a curated email connector disabled by default', async () => {
    const profile = {
      kind: 'gmail',
      label: 'Gmail',
      account_scope: 'Personal Google Account',
      authentication: 'OAuth 2.0',
      requirements: [],
    };
    const fetchMock = jest.fn((url: string, options?: RequestInit) => {
      if (url.endsWith('/email-connectors/profiles')) {
        return jsonResponse([profile]);
      }
      if (url.endsWith('/email-connectors') && options?.method === 'POST') {
        return jsonResponse({ ...stdioServer, connector_kind: 'gmail', enabled: false }, 201);
      }
      return jsonResponse([]);
    });
    global.fetch = fetchMock as any;

    render(<McpServersSection />);
    expect(await screen.findByText('Add Gmail')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Add Gmail'));
    fireEvent.change(screen.getByLabelText('Account'), {
      target: { value: 'person@example.com' },
    });
    fireEvent.change(screen.getByLabelText('Command'), { target: { value: 'mail-mcp' } });
    fireEvent.click(screen.getByText('Add Server'));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/v1/mcp/email-connectors',
        expect.objectContaining({ method: 'POST' })
      );
    });
    const [, options] = fetchMock.mock.calls.find(
      ([url, opts]: [string, RequestInit?]) =>
        url.endsWith('/email-connectors') && opts?.method === 'POST'
    )!;
    expect(JSON.parse((options as RequestInit).body as string)).toMatchObject({
      connector_kind: 'gmail',
      account_label: 'person@example.com',
    });
  });

  it('runs a connection test and lists the discovered tools', async () => {
    const fetchMock = jest.fn((url: string, options?: RequestInit) => {
      if (url.endsWith('/test')) {
        return jsonResponse({
          ok: true,
          error: null,
          tools: [
            { name: 'read_file', description: '' },
            { name: 'write_file', description: '' },
          ],
        });
      }
      return jsonResponse([stdioServer]);
    });
    global.fetch = fetchMock as any;

    render(<McpServersSection />);
    await screen.findByText('filesystem');

    fireEvent.click(screen.getByText('Test'));

    const result = await screen.findByTestId('mcp-test-result-1');
    expect(result.textContent).toContain('2 tools available');
    expect(result.textContent).toContain('read_file');
    expect(fetchMock).toHaveBeenCalledWith('/api/v1/mcp/servers/1/test', { method: 'POST' });
  });

  it('surfaces a failed connection test', async () => {
    const fetchMock = jest.fn((url: string) => {
      if (url.endsWith('/test')) {
        return jsonResponse({ ok: false, error: 'Could not start MCP server', tools: [] });
      }
      return jsonResponse([stdioServer]);
    });
    global.fetch = fetchMock as any;

    render(<McpServersSection />);
    await screen.findByText('filesystem');

    fireEvent.click(screen.getByText('Test'));

    const result = await screen.findByTestId('mcp-test-result-1');
    expect(result.textContent).toContain('Connection failed: Could not start MCP server');
  });
});

it('keeps the newly saved Gmail server editable when OAuth needs configuration', async () => {
  const saved = { ...stdioServer, mcp_server_id: 12, name: 'gmail', transport: 'http', command: null, url: 'https://gmailmcp.googleapis.com/mcp/v1', headers: {} };
  let created = false;
  global.fetch = jest.fn((url: string, options?: RequestInit) => {
    if (url.endsWith('/oauth/start')) return jsonResponse({ detail: 'Configure the Google OAuth application' }, 409);
    if (url.endsWith('/oauth')) return jsonResponse({ providers: [{ id: 'google', label: 'Google', ready: false, scopes: [] }], status: 'disconnected' });
    if (options?.method === 'POST') { created = true; return jsonResponse(saved, 201); }
    return jsonResponse(created ? [saved] : []);
  }) as any;
  render(<McpServersSection />);
  await screen.findByText('No MCP servers configured yet.');
  fireEvent.click(screen.getByRole('button', { name: 'Configure Gmail' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save and connect with Google' }));
  expect(await screen.findByText('Configure the Google OAuth application')).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Edit MCP Server' })).toBeInTheDocument();
  expect(screen.getByLabelText('Name')).toHaveValue('gmail');
  expect(await screen.findByRole('button', { name: 'Connect with Google' })).toBeDisabled();
});

it('explains Bridge credentials and local networking during Proton setup', async () => {
  global.fetch = jest.fn(() => jsonResponse([])) as any;
  render(<McpServersSection />);
  await screen.findByText('No MCP servers configured yet.');
  fireEvent.click(screen.getByRole('button', { name: 'Configure Proton Mail' }));
  expect(screen.getByRole('link', { name: 'Install Proton Mail Bridge' })).toHaveAttribute('href', 'https://proton.me/mail/bridge');
  expect(screen.getByText(/Use the Bridge password, which is separate/)).toBeInTheDocument();
  expect(screen.getByText(/localhost cannot reach Bridge/)).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: /connect with Google/ })).not.toBeInTheDocument();
});
