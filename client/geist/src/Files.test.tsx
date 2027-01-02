import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import Files from './Files';

jest.mock('./Components/FileUpload', () => ({ __esModule: true,
  default: ({ onUploadStored }: { onUploadStored: () => void }) => (
    <button onClick={onUploadStored}>Notify stored upload</button>
  ),
}));
const originalFetch = global.fetch;
afterEach(() => { global.fetch = originalFetch; });

it.each([false, true])('refreshes a stored file without closing the upload batch (processed=%s)', async (processed) => {
  global.fetch = jest.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => ({ files: [] }) })
    .mockResolvedValueOnce({ ok: true, json: async () => ({ files: [{
      file_id: 1, original_filename: 'stored.txt', filename: 'stored.txt',
      file_size: 5, mime_type: 'text/plain', upload_date: '2026-10-13T00:00:00Z',
      is_processed: processed, processing_error: processed ? 'Extraction failed' : null,
    }] }) });
  render(<Files />);
  await screen.findByText('No files uploaded yet.');
  fireEvent.click(screen.getByRole('button', { name: 'Upload Files' }));
  fireEvent.click(screen.getByRole('button', { name: 'Notify stored upload' }));
  await screen.findByRole('heading', { name: 'stored.txt' });
  expect(screen.getByRole('button', { name: 'Hide Upload' })).toBeInTheDocument();
  expect(screen.getByText(processed ? 'Extraction failed' : 'Processing')).toBeInTheDocument();
});


it('shows one status per file and retries in place while other files are searchable', async () => {
  const items = ['failed', 'searchable', 'needs_text_recognition', 'waiting'].map((processing_status, i) => ({
    processing_status, file_id: i + 1, original_filename: 'example' + i + '.pdf', filename: 'example' + i + '.pdf',
    file_size: 10, mime_type: 'application/pdf', upload_date: '2026-10-13T00:00:00Z',
    is_processed: processing_status !== 'waiting',
    processing_error: i === 2 ? 'Needs text recognition. Upload a PDF with selectable text.' : undefined,
  }));
  global.fetch = jest.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => ({ files: items }) })
    .mockResolvedValueOnce({ ok: true })
    .mockResolvedValueOnce({ ok: true, json: async () => ({ files: [
      { ...items[0], processing_status: 'searchable' }, ...items.slice(1),
    ] }) });
  render(<Files />);
  await screen.findByText('Waiting');
  expect(screen.getAllByText(/Needs text recognition/)).toHaveLength(1);
  expect(screen.getAllByText('View Content')).toHaveLength(1);
  fireEvent.click(screen.getByText('Retry processing'));
  await screen.findByText('example0.pdf');
  expect(global.fetch).toHaveBeenCalledWith('/api/v1/files/1/reprocess', { method: 'POST' });
  await waitFor(() => expect(screen.getAllByText('Searchable')).toHaveLength(2));
  expect(screen.getAllByText('example0.pdf')).toHaveLength(1);
});
