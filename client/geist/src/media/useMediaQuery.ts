import React, { useCallback, useEffect, useState } from 'react';
import { getMediaErrorMessage, mediaRequest, MediaRequestError } from './api';

export function useMediaQuery<T>(
  path: string,
  shouldPoll: (data: T) => boolean,
  enabled = true,
) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState('');
  const [revision, refresh] = React.useReducer((n: number) => n + 1, 0);
  const reload = useCallback(() => refresh(), []);

  useEffect(() => {
    if (!enabled) return;
    let ignore = false;
    let failures = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      try {
        const value = await mediaRequest<T>(path);
        if (ignore) return;
        setError('');
        failures = 0;
        setData(value);
        if (shouldPoll(value)) timer = setTimeout(poll, document.hidden ? 10000 : 2000);
      } catch (err) {
        if (ignore) return;
        setError(getMediaErrorMessage(err));
        if (
          !(err instanceof MediaRequestError) ||
          err.status >= 500 ||
          [408, 429].includes(err.status)
        ) {
          timer = setTimeout(poll, Math.min(30000, 2000 * 2 ** failures++));
        }
      }
    };
    void poll();
    return () => {
      ignore = true;
      clearTimeout(timer);
    };
  }, [path, revision, shouldPoll, enabled]);

  return { data, error, setError, reload };
}
