export const MEDIA_API_BASE = '/api/v1/media';

export class MediaRequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export function getMediaErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function mediaJobFileBaseUrl(jobId: string): string {
  return `${MEDIA_API_BASE}/jobs/${jobId}/file/`;
}

export async function mediaRequest<T>(
  path: string,
  method = 'GET',
  body?: unknown,
): Promise<T> {
  const res = await fetch(MEDIA_API_BASE + path, {
    method,
    ...(body
      ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
      : {}),
  });
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail;
    throw new MediaRequestError(
      typeof detail === 'string' ? detail : 'Check the generation settings and try again.',
      res.status,
    );
  }
  return res.status === 204 ? (undefined as T) : res.json();
}
