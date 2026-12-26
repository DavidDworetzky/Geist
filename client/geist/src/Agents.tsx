import React, { FormEvent, useContext, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { currentProfile, profilesApi, switchProfile } from './agentProfiles';
import { Profiles } from './Components/ProfileSwitcher';
import ReviewPanel from './Components/ReviewPanel';
import ConnectionsPanel from './Components/ConnectionsPanel';
import ProjectPanel from './Components/ProjectPanel';
import BrowserPanel from './Components/BrowserPanel';
import ArchivePanel from './Components/ArchivePanel';
import './Agents.css';

function ProfileManager() {
  const profiles = useContext(Profiles);
  const [name, setName] = useState('');
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);

  async function create(event: FormEvent) {
    event.preventDefault();
    if (saving || !name.trim()) return;
    setSaving(true);
    setError('');
    try {
      const response = await fetch(profilesApi, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name.trim() }),
      });
      const result = await response.json();
      if (!response.ok) {
        setError(typeof result.detail === 'string' ? result.detail : 'Check the agent name.');
        return;
      }
      switchProfile(result.key, '/agents');
    } catch {
      setError('Unable to open the new agent. Reload to check your list.');
    } finally { setSaving(false); }
  }

  return <section className="agent-card" aria-labelledby="agent-list-heading">
    <h2 id="agent-list-heading">Local agents</h2>
    <p>Each agent has separate chats, files, skills, permissions and connections. Installed models and your account are shared. Anyone with access to this workspace can switch agents.</p>
    <ul className="agent-list">
      {profiles.map(profile => <li key={profile.key}>
        <strong>{profile.name}</strong>
        {profile.key === currentProfile() ? <span>Active</span> :
          <button type="button" className="button button-secondary button-small"
            onClick={() => switchProfile(profile.key)}>Open {profile.name}</button>}
      </li>)}
    </ul>
    <form onSubmit={create} className="agent-create">
      <label>New agent name
        <input className="form-control" type="text" value={name} maxLength={64} required
          placeholder="Work" autoComplete="off" onChange={event => setName(event.target.value)} />
      </label>
      <button className="button" disabled={saving || !name.trim()}>Create and switch</button>
    </form>
    {error && <p role="alert">{error}</p>}
  </section>;
}

const sections = [
  { key: 'profiles', name: 'Profiles', component: ProfileManager },
  { key: 'review', name: 'Independent review', component: ReviewPanel },
  { key: 'connections', name: 'Connections', component: ConnectionsPanel },
  { key: 'project', name: 'Project', component: ProjectPanel },
  { key: 'browser', name: 'Browser', component: BrowserPanel },
  { key: 'backup', name: 'Backup and restore', component: ArchivePanel },
];

export default function Agents() {
  const { hash } = useLocation();
  const section = sections.find(item => '#' + item.key === hash) ?? sections[0];
  const Panel = section.component;
  return <section className="agent-page">
    <header className="page-header">
      <div><p className="section-eyebrow">Local workspace</p><h1>Agents</h1></div>
    </header>
    <nav className="settings-tabs" aria-label="Agent controls">
      {sections.map(item => <Link key={item.key} to={'/agents#' + item.key}
        aria-current={section === item ? 'page' : undefined}
        className={'settings-tab' + (section === item ? ' active' : '')}>{item.name}</Link>)}
    </nav>
    <Panel key={currentProfile()} />
  </section>;
}
