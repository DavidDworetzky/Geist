import React, { createContext, useContext } from 'react';
import { useNavigate } from 'react-router-dom';
import { currentProfile, personal, Profile, switchProfile } from '../agentProfiles';

export const Profiles = createContext<Profile[]>([personal]);

export default function ProfileSwitcher() {
  const profiles = useContext(Profiles);
  const navigate = useNavigate();
  return <label className="agent-switch">
    <span>Agent</span>
    <select aria-label="Active local agent" value={currentProfile()}
      onChange={event => event.target.value === 'manage'
        ? navigate('/agents') : switchProfile(event.target.value)}>
      {profiles.map(p => <option key={p.key} value={p.key}>{p.name}</option>)}
      <option value="manage">Manage agents…</option>
    </select>
  </label>;
}
