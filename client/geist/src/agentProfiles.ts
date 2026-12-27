export const personalKey = 'default';
const storage = 'geist.localProfile.v1';
const header = 'X-Geist-Profile';
const routeKey = 'agentProfile';
export const isProfileKey = (value: string) => /^(default|[a-f0-9]{32})$/.test(value);

export interface Profile { key: string; name: string }
export const personal: Profile = { key: personalKey, name: 'Personal' };
export const profilesApi = '/api/v1/profiles/';

export function initialSelection(location: URL, saved: string | null): string {
  const requested = location.searchParams.getAll(routeKey);
  const value = requested.length ? requested[0] : saved ?? personalKey;
  if (requested.length > 1 || !isProfileKey(value)) throw new Error('Unknown agent profile');
  return value;
}

// Once installed, a document and all its in-flight work keep the same owner.
// Switching loads a fresh document so React state, prompts and permissions cannot carry over.
let selected = personalKey;

export function switchProfile(key: string, destination = '/chat') {
  if (!isProfileKey(key)) throw new Error('Invalid profile');
  sessionStorage.setItem(storage, key);
  window.location.replace(destination);
}

export function profileStorageKey(name: string) {
  return selected === personalKey ? name : name + '.' + selected;
}

function ownedApi(url: URL) {
  return url.origin === window.location.origin &&
    /^\/(agent|adapter|api\/v1)\//.test(url.pathname) &&
    !url.pathname.startsWith('/api/v1/internal/');
}

export function profileUrl(path: string, key = selected) {
  if (key === personalKey) return path;
  const url = new URL(path, window.location.origin);
  if (!ownedApi(url)) return path;
  url.searchParams.set('__geist_profile', key);
  return url.pathname + url.search + url.hash;
}

export function profileFetch(fetcher: typeof fetch, key: string): typeof fetch {
  return (input, init) => {
    const request = typeof Request !== 'undefined' && input instanceof Request ? input : undefined;
    const url = new URL(request?.url ?? String(input), window.location.href);
    if (key === personalKey || !ownedApi(url)) return fetcher(input, init);
    const headers = new Headers(init?.headers ?? request?.headers);
    headers.set(header, key);
    return fetcher(input, { ...init, headers, cache: 'no-store' });
  };
}

export async function installProfileScope(): Promise<Profile[]> {
  const url = new URL(window.location.href);
  selected = initialSelection(url, sessionStorage.getItem(storage));
  if (url.searchParams.has(routeKey)) {
    sessionStorage.setItem(storage, selected);
    url.searchParams.delete(routeKey);
  }
  // Resolve the landing page before profile verification yields to the host.
  // A deferred root redirect could otherwise overwrite an incoming tray link.
  if (url.pathname === '/') url.pathname = '/chat';
  if (url.href !== window.location.href) {
    window.history.replaceState(window.history.state, '', url);
  }
  window.fetch = profileFetch(window.fetch.bind(window), selected);
  window.addEventListener('pageshow', event => {
    if (event.persisted && (sessionStorage.getItem(storage) ?? personalKey) !== selected) {
      window.location.reload();
    }
  });
  const result = await fetch(profilesApi, { cache: 'no-store' });
  if (!result.ok) throw new Error('Profile unavailable');
  const { active, profiles } = await result.json();
  if (active !== selected || !Array.isArray(profiles) ||
      !profiles.some(p => p.key === selected) ||
      !profiles.every(p => typeof p.name === 'string' && isProfileKey(p.key))) {
    throw new Error('Profile unavailable');
  }
  return profiles;
}

export function currentProfile() {
  return selected;
}
