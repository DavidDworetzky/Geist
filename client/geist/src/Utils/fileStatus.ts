export type FileStatus = 'waiting' | 'processing' | 'searchable' | 'needs_text_recognition' | 'unsupported' | 'failed';

export interface ProcessingInfo {
  is_processed: boolean;
  processing_error?: string;
  processing_status?: FileStatus;
}

export const fileStatus = (file: ProcessingInfo): FileStatus => file.processing_status ??
  (file.processing_error ? 'failed' : file.is_processed ? 'searchable' : 'processing');

export const isSearchable = (file: ProcessingInfo) =>
  fileStatus(file) === 'searchable' && file.is_processed && !file.processing_error;

export const statusLabels: Record<FileStatus, string> = {
  waiting: 'Waiting',
  processing: 'Processing',
  searchable: 'Searchable',
  needs_text_recognition: 'Needs text recognition. Upload a PDF with selectable text.',
  unsupported: 'Unsupported format. Export to DOCX, XLSX or PDF.',
  failed: 'Processing failed.',
};
