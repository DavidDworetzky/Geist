import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import MemoryExplorer from '../MemoryExplorer';


const response = (body: unknown = {}) => Promise.resolve({
  ok: true,
  json: async () => body,
} as Response);


describe('MemoryExplorer', () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  const fact = { memory_id: 7, content: 'Cobalt', origin: 'extracted' };
  const source = {
    chat_id: 42, turn_id: 'original', turn_index: 9, role: 'user', title: 'Design notes',
    timestamp: '2026-11-01T12:00:00Z', source_id: 'a'.repeat(64), snippet: 'I prefer cobalt.',
  };

  it('checks the source on demand and uses the current position when opening it', async () => {
    const onOpen = jest.fn();
    global.fetch = jest.fn()
      .mockResolvedValueOnce(await response({ facts: [fact] }))
      .mockResolvedValueOnce(await response(source))
      .mockResolvedValueOnce(await response({ ...source, turn_index: 6 }));
    render(<MemoryExplorer scope="user" folderId={null} onOpenSource={onOpen} />);
    fireEvent.click(screen.getByText('Profile memory'));
    const why = await screen.findByRole('button', { name: 'Why this memory?' });
    expect(global.fetch).toHaveBeenCalledTimes(1);
    fireEvent.click(why);
    expect(await screen.findByText(source.snippet)).toBeInTheDocument();
    expect(screen.getByText('Extracted from your message')).toBeInTheDocument();
    expect(global.fetch).toHaveBeenLastCalledWith('/api/v1/memory/source',
      expect.objectContaining({ cache: 'no-store', method: 'POST',
        body: JSON.stringify({ memory_id: 7, folder_id: null }) }));
    fireEvent.click(screen.getByRole('button', { name: 'Open original message' }));
    await waitFor(() => expect(onOpen).toHaveBeenCalledWith({ ...source, turn_index: 6 }));
    expect(screen.queryByText(source.snippet)).not.toBeInTheDocument();
  });

  it.each([
    { ok: false, status: 404 },
    { ok: true, json: async () => ({ ...source, source_id: 'b'.repeat(64) }) },
  ])('clears a revoked or changed source before navigation', async result => {
    const onOpen = jest.fn();
    global.fetch = jest.fn().mockResolvedValueOnce(await response({ facts: [fact] }))
      .mockResolvedValueOnce(await response(source)).mockResolvedValueOnce(result);
    render(<MemoryExplorer scope="user" folderId={null} onOpenSource={onOpen} />);
    fireEvent.click(screen.getByText('Profile memory'));
    fireEvent.click(await screen.findByRole('button', { name: 'Why this memory?' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Open original message' }));
    expect(await screen.findByText(/original message is unavailable/)).toBeInTheDocument();
    expect(screen.queryByText(source.snippet)).not.toBeInTheDocument();
    expect(onOpen).not.toHaveBeenCalled();
  });

  it('cancels source checks and discards results when leaving a folder', async () => {
    const fetchMock = jest.fn().mockResolvedValueOnce(await response({
      results: [{ ...fact, record_type: 'folder_fact' }],
    })).mockImplementationOnce(() => new Promise(() => {}));
    global.fetch = fetchMock;
    const { rerender } = render(<MemoryExplorer scope="folder" folderId={3} />);
    fireEvent.click(screen.getByText('Folder memory'));
    fireEvent.change(screen.getByLabelText('Search memory'), { target: { value: 'cobalt' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run memory search' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Why this memory?' }));
    const request = fetchMock.mock.calls[1][1];
    expect(JSON.parse(request.body)).toEqual({ memory_id: 7, folder_id: 3 });
    rerender(<MemoryExplorer scope="folder" folderId={4} />);
    expect(request.signal.aborted).toBe(true);
    expect(screen.queryByText('Cobalt')).not.toBeInTheDocument();
  });

  it.each([
    ['edited', /You edited this memory/],
    ['unknown', /No verified source/],
    ['summary', /generated this summary/],
  ])('explains %s records without fabricating a citation', async (origin, expected) => {
    global.fetch = jest.fn().mockResolvedValueOnce(await response({ facts: [{ ...fact, origin }] }));
    render(<MemoryExplorer scope="user" folderId={null} />);
    fireEvent.click(screen.getByText('Profile memory'));
    fireEvent.click(await screen.findByRole('button', { name: 'Why this memory?' }));
    expect(screen.getByText(expected)).toBeInTheDocument();
    expect(global.fetch).toHaveBeenCalledTimes(1);
  });

  it('reviews, corrects, and forgets profile facts', async () => {
    const fetchMock = jest.fn()
      .mockImplementationOnce(() => response({
        facts: [{ memory_id: 7, content: 'Remember cobalt.' }],
      }))
      .mockImplementationOnce(() => response({
        memory_id: 7,
        content: 'Remember cerulean.',
      }))
      .mockImplementationOnce(() => response({
        facts: [{ memory_id: 7, content: 'Remember cerulean.' }],
      }))
      .mockImplementationOnce(() => response())
      .mockImplementationOnce(() => response({ facts: [] }));
    global.fetch = fetchMock as typeof fetch;
    render(<MemoryExplorer scope="user" folderId={null} />);

    fireEvent.click(screen.getByText('Profile memory'));
    expect(await screen.findByText('Remember cobalt.')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Edit saved memory' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit memory' }), {
      target: { value: 'Remember cerulean.' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save memory' }));
    expect(await screen.findByText('Remember cerulean.')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Forget saved memory' }));
    await waitFor(() => expect(screen.queryByText('Remember cerulean.')).not.toBeInTheDocument());
    expect(fetchMock).toHaveBeenCalledWith('/api/v1/memory/records/7', {
      method: 'DELETE',
    });
  });

  it('runs search inside the selected folder scope', async () => {
    const fetchMock = jest.fn().mockImplementationOnce(() => response({
      results: [{
        memory_id: 9,
        content: 'Topaz launches Friday.',
        record_type: 'folder_summary',
        score: 0.9,
      }],
    }));
    global.fetch = fetchMock as typeof fetch;
    render(<MemoryExplorer scope="folder" folderId={3} />);

    fireEvent.click(screen.getByText('Folder memory'));
    fireEvent.change(screen.getByRole('textbox', { name: 'Search memory' }), {
      target: { value: 'topaz' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Run memory search' }));

    expect(await screen.findByText('Topaz launches Friday.')).toBeInTheDocument();
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toMatchObject({
      query: 'topaz',
      scope: 'folder',
      folder_id: 3,
    });
  });
});
