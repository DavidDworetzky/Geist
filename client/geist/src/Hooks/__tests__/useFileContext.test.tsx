import { act, renderHook } from '@testing-library/react';
import useFileContext from '../useFileContext';
import { fileReferenceParser } from '../../Utils/fileReferenceParser';

const originalFetch = global.fetch;
afterEach(() => {
  global.fetch = originalFetch;
  fileReferenceParser.updateAvailableFiles([]);
});

it('only suggests searchable files and rechecks a reference before adding content to chat', async () => {
  const files = ['failed', 'needs_text_recognition', 'unsupported', 'processing', 'waiting', 'searchable']
    .map((processing_status, index) => ({
      processing_status, is_processed: true, file_id: index + 1, filename: processing_status + '.pdf',
      original_filename: processing_status + '.pdf',
    }));
  const content = { is_processed: true, processing_status: 'searchable', extracted_text: 'blue orchard' };
  const ok = (data: unknown) => ({ ok: true, json: async () => data });
  global.fetch = jest.fn()
    .mockResolvedValueOnce(ok({ files }))
    .mockResolvedValueOnce(ok(content))
    .mockResolvedValueOnce(ok({ files }))
    .mockResolvedValueOnce(ok({ ...content, processing_status: 'failed' }));
  const { result } = renderHook(() => useFileContext());
  await act(async () => {
    const message = await result.current.processMessage('Summarize @searchable.pdf and @failed.pdf');
    expect(message.contexts).toHaveLength(1);
    expect(message.enhancedMessage).toContain('blue orchard');
    expect(message.hasUnresolvedReferences).toBe(true);
    expect(fileReferenceParser.getFileSuggestions('@').map(item => item.file_id)).toEqual([6]);
  });
  await act(async () => {
    const message = await result.current.processMessage('Summarize @searchable.pdf');
    expect(message.contexts).toHaveLength(0);
    expect(message.enhancedMessage).not.toContain('blue orchard');
    expect(message.hasUnresolvedReferences).toBe(true);
  });
});
