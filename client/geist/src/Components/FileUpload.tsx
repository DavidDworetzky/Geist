import React, { useState, useCallback, useEffect, useRef } from 'react';
import { useDropzone } from 'react-dropzone';
import { waitForFileJob } from '../Utils/waitForFileJob';

interface FileUploadProps {
  onFileUpload?: (file: File) => void;
  onUploadStored?: () => void;
  onUploadComplete?: (response: any) => void;
  onUploadError?: (error: string) => void;
  multiple?: boolean;
  maxSize?: number;
  acceptedFileTypes?: string[];
  showStoredStatus?: boolean;
}

const FileUpload: React.FC<FileUploadProps> = ({
  onFileUpload,
  onUploadStored,
  onUploadComplete,
  onUploadError,
  multiple = false,
  showStoredStatus = true,
  maxSize = 50 * 1024 * 1024,
  acceptedFileTypes = ['.pdf', '.txt', '.docx', '.xlsx', '.csv', '.md', '.json', '.xml']
}) => {
  const [messages, setMessages] = useState<string[]>([]);
  const batch = useRef<AbortController | null>(null);
  useEffect(() => () => batch.current?.abort(), []);

  const onDrop = useCallback(async (files: File[]) => {
    if (files.length === 0) return;
    batch.current?.abort();
    const controller = new AbortController();
    batch.current = controller;
    const { signal } = controller;
    setMessages(files.map(file => 'Waiting to upload ' + file.name));

    const upload = async (file: File, index: number) => {
      let stored = false;
      const report = (message: string) => {
        if (signal.aborted) return;
        const visible = !stored || showStoredStatus;
        setMessages(current => current.map((value, i) => i === index ? (visible ? message : '') : value));
      };
      try {
        onFileUpload?.(file);
        report('Uploading ' + file.name + '...');
        const formData = new FormData();
        formData.append('file', file);
        const response = await fetch('/api/v1/files/upload', { method: 'POST', signal, body: formData });
        const result = await response.json();
        if (signal.aborted) return;
        if (!response.ok) throw new Error(result.detail || 'Upload failed');
        stored = true;
        onUploadStored?.();
        const status = result.processing_status;
        if (status?.error || ['failed', 'unsupported', 'needs_text_recognition'].includes(status?.status)) {
          throw new Error(status.error || 'File processing failed.');
        }
        if (typeof status?.job_id === 'number') {
          report(file.name + ' uploaded. Processing text...');
          const ready = await waitForFileJob(status.job_id, signal);
          if (signal.aborted) return;
          if (!ready) {
            report(file.name + ' uploaded. Check Files for processing status.');
            return;
          }
        }
        report(file.name + ' is searchable.');
        onUploadComplete?.(result);
      } catch (error) {
        if (signal.aborted) return;
        const message = error instanceof Error ? error.message : 'Upload failed';
        report(file.name + ': ' + message);
        onUploadError?.(message);
      } finally {
        if (stored && !signal.aborted) onUploadStored?.();
      }
    };

    // Bound in-flight requests but let other files make progress while a job runs.
    let next = 0;
    const worker = async () => {
      while (!signal.aborted && next < files.length) {
        const index = next++;
        await upload(files[index], index);
      }
    };
    await Promise.all(Array.from({ length: Math.min(files.length, 3) }, worker));
  }, [onFileUpload, onUploadComplete, onUploadError, onUploadStored, showStoredStatus]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    onDropRejected: rejections => setMessages(rejections.map(({ file, errors }) =>
      file.name + ': ' + errors[0].message
    )),
    multiple,
    maxSize,
    accept: acceptedFileTypes.reduce((acc, type) => {
      if (type.startsWith('.')) (acc['application/octet-stream'] ??= []).push(type);
      else acc[type] = [];
      return acc;
    }, {} as Record<string, string[]>)
  });

  return (
    <div className="file-upload">
      <div {...getRootProps()} className={'file-dropzone' + (isDragActive ? ' drag-active' : '')}>
        <input {...getInputProps()} aria-label="Choose files to upload" />
        <p className="file-upload-title">{isDragActive ? 'Drop files here' : 'Drag and drop files here'}</p>
        <p className="settings-description">or click to select files</p>
        <p className="settings-description">Supported formats: {acceptedFileTypes.join(', ')}</p>
        <p className="settings-description">Max file size: {Math.round(maxSize / (1024 * 1024))}MB</p>
      </div>
      <div aria-live="polite">
        {messages.map((message, i) => message && <p key={i} className="file-upload-message">{message}</p>)}
      </div>
    </div>
  );
};

export default FileUpload;
