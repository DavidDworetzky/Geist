import { useEffect, useState } from 'react';

import { formatTimestamp, localTimeZone, normalNextRun, requestRoutine, Routine } from './routineApi';

const zones = [
  'UTC', 'America/New_York', 'America/Chicago', 'America/Denver', 'America/Los_Angeles',
  'Europe/London', 'Europe/Berlin', 'Asia/Tokyo', 'Australia/Sydney',
];

export interface Schedule {
  mode: 'interval' | 'cron' | 'once';
  minutes: number;
  expression: string;
  timezone: string;
  localTime: string;
  repeat: string;
  missed: 'latest' | 'skip';
}

function localMinute(value: Date): string {
  const offset = value.getTimezoneOffset() * 60000;
  return new Date(value.getTime() - offset).toISOString().slice(0, 16);
}

export function readSchedule(routine: Routine | null): Schedule {
  return {
    mode: routine?.run_at ? 'once' : routine?.cron_expression ? 'cron' : 'interval',
    minutes: routine?.interval_minutes ?? 60,
    expression: routine?.cron_expression || '0 9 * * 1-5',
    timezone: routine?.cron_expression ? routine.timezone || 'UTC' : localTimeZone(),
    localTime: routine?.run_at ? localMinute(new Date(routine.run_at)) : '',
    repeat: routine?.repeat_count && !routine.run_at ? String(routine.repeat_count) : '',
    missed: routine?.missed_policy ?? 'latest',
  };
}

function absoluteTime(time: string, routine: Routine | null): string | null {
  if (!time) return null;
  // Preserve the original instant, including a saved second-fold timestamp or seconds.
  if (routine?.run_at && localMinute(new Date(routine.run_at)) === time) return routine.run_at;
  const date = new Date(time);
  return Number.isFinite(date.getTime()) && localMinute(date) === time ? date.toISOString() : null;
}

export function schedulePayload(value: Schedule, original: Routine | null) {
  return {
    interval_minutes: value.mode === 'interval' ? value.minutes : original?.interval_minutes ?? 60,
    cron_expression: value.mode === 'cron' ? value.expression.trim() : null,
    timezone: value.mode === 'cron' ? value.timezone.trim() : 'UTC',
    run_at: value.mode === 'once' ? absoluteTime(value.localTime, original) : null,
    repeat_count: value.mode === 'once' ? 1 : value.repeat ? Number(value.repeat) : null,
    missed_policy: value.missed,
  };
}

export function validSchedule(value: Schedule, original: Routine | null) {
  if (value.mode === 'once') {
    const instant = absoluteTime(value.localTime, original);
    return Boolean(instant && (instant === original?.run_at || new Date(instant).getTime() > Date.now()));
  }
  const total = Number(value.repeat);
  if (value.repeat && (!Number.isInteger(total) || total <= 0 || total > 10000)) return false;
  if (value.repeat && !original?.run_at && total < (original?.scheduled_count ?? 0)) return false;
  return value.mode === 'interval'
    ? Number.isInteger(value.minutes) && value.minutes >= 5 && value.minutes <= 10080
    : Boolean(value.expression.trim() && value.timezone.trim());
}

function Preview({ value, original }: { value: Schedule; original: Routine | null }) {
  const [times, setTimes] = useState<string[]>([]);
  const [error, setError] = useState('');
  const schedule = schedulePayload(value, original);
  const valid = validSchedule(value, original);
  const priorRuns = original?.run_at || schedule.run_at ? 0 : (original?.scheduled_count ?? 0);
  const remaining = schedule.repeat_count == null ? null : schedule.repeat_count - priorRuns;
  const payload = JSON.stringify({ ...schedule, repeat_count: remaining });
  const prior = schedulePayload(readSchedule(original), original);
  const preserve = original && schedule.run_at === prior.run_at
    && schedule.cron_expression === prior.cron_expression
    && schedule.timezone === prior.timezone && schedule.interval_minutes === prior.interval_minutes;
  const saved = preserve && original ? normalNextRun(original) : null;
  const complete = (remaining !== null && remaining <= 0)
    || (preserve && original?.run_at && !original.enabled && new Date(original.run_at).getTime() <= Date.now());

  useEffect(() => {
    setError('');
    setTimes([]);
    if (!valid || complete || saved) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const data = await requestRoutine<{ occurrences: string[] }>(
          'preview', 'POST', JSON.parse(payload), controller.signal
        );
        if (!controller.signal.aborted) setTimes(data.occurrences);
      } catch (err) {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : 'Preview unavailable.');
      }
    }, 250);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [complete, saved, valid, payload]);

  if (!valid) return (
    <p className="settings-description">
      {value.mode === 'once'
        ? 'Choose a valid future time in ' + localTimeZone() + '.'
        : remaining !== null && remaining < 0
          ? 'The total cannot be lower than the number already claimed.'
          : 'Check your schedule and run count.'}
    </p>
  );
  if (complete) return <p className="settings-description">This schedule has ended.</p>;
  if (error) return <p className="notice notice-error" role="alert">{error}</p>;
  const occurrences = saved ? [saved] : times;
  return (
    <div className="routine-preview settings-description" aria-live="polite">
      <strong>{original && !original.enabled ? 'If enabled' : 'Next up'} · {localTimeZone()}</strong>
      {occurrences.length === 0 ? 'Checking schedule…' : occurrences.map(time => (
        <time key={time} dateTime={time}>{formatTimestamp(time)}</time>
      ))}
    </div>
  );
}

export default function RoutineSchedule({ value, original, onChange }: {
  value: Schedule;
  original: Routine | null;
  onChange: (value: Schedule) => void;
}) {
  return (
    <div className="settings-subsection">
      <div className="routine-grid">
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-schedule-type">Schedule</label>
          <select id="routine-schedule-type" className="form-control" value={value.mode}
            onChange={event => onChange({ ...value, mode: event.target.value as Schedule['mode'] })}>
            <option value="interval">Fixed interval</option>
            <option value="cron">Cron expression</option>
            <option value="once">One time</option>
          </select>
        </div>
        {value.mode === 'once' && (
          <div className="settings-field">
            <label htmlFor="routine-once" className="settings-label">Run at (local time)</label>
            <input className="form-control" id="routine-once" type="datetime-local"
              value={value.localTime} onChange={event => onChange({ ...value, localTime: event.target.value })} />
          </div>
        )}
        {value.mode === 'interval' && (
          <div className="settings-field">
            <label className="settings-label" htmlFor="routine-interval">Interval (minutes)</label>
            <input id="routine-interval" className="form-control" type="number" min={5} max={10080}
              value={Number.isNaN(value.minutes) ? '' : value.minutes}
              onChange={event => onChange({ ...value, minutes: event.target.valueAsNumber })} />
          </div>
        )}
        {value.mode === 'cron' && <>
          <div className="settings-field">
            <label className="settings-label" htmlFor="routine-cron">Cron expression</label>
            <input id="routine-cron" className="form-control" value={value.expression} maxLength={100}
              onChange={event => onChange({ ...value, expression: event.target.value })} placeholder="0 9 * * 1-5" />
          </div>
          <div className="settings-field">
            <label className="settings-label" htmlFor="routine-timezone">Time zone</label>
            <input id="routine-timezone" className="form-control" list="routine-timezone-options"
              value={value.timezone} maxLength={100}
              onChange={event => onChange({ ...value, timezone: event.target.value })} />
            <datalist id="routine-timezone-options">
              {Array.from(new Set([localTimeZone(), ...zones])).map(tz => <option key={tz} value={tz} />)}
            </datalist>
          </div>
        </>}
      </div>
      {value.mode === 'cron' && (
        <p className="settings-description">
          Enter minute, hour, day of month, month and weekday. A missing local time is skipped.
          A repeated time runs once, on the first occurrence.
        </p>
      )}
      <div className="routine-grid">
        {value.mode !== 'once' && (
          <div className="settings-field">
            <label className="settings-label" htmlFor="routine-repeat">Total scheduled runs</label>
            <input className="form-control" id="routine-repeat" type="number" min={1} max={10000}
              value={value.repeat} placeholder="Unlimited"
              onChange={event => onChange({ ...value, repeat: event.target.value })} />
          </div>
        )}
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-missed">After a missed run</label>
          <select id="routine-missed" className="form-control" value={value.missed}
            onChange={event => onChange({ ...value, missed: event.target.value as Schedule['missed'] })}>
            <option value="latest">Run the latest occurrence</option>
            <option value="skip">Skip if over two minutes late</option>
          </select>
        </div>
      </div>
      {value.mode !== 'once' && <p className="settings-description">
        {original?.scheduled_count && !original.run_at ? original.scheduled_count + ' already claimed. ' : ''}
        Failed attempts count. Manual tests and skipped runs do not.
      </p>}
      <Preview value={value} original={original} />
    </div>
  );
}
