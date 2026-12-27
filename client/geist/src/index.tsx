import React from 'react';
import ReactDOM from 'react-dom/client';
import './index.css';
import App from './App';
import reportWebVitals from './reportWebVitals';
import { GeistPluginHost, installGeistPluginRuntime } from './plugins/runtime';
import { installProfileScope, personalKey, switchProfile } from './agentProfiles';
import { Profiles } from './Components/ProfileSwitcher';

const root = ReactDOM.createRoot(
  document.getElementById('root') as HTMLElement
);
// The desktop's identity and sync surfaces must mount even for a stale local profile.
// The data-bearing application still waits for server verification.
const profileReady = installProfileScope();
installGeistPluginRuntime();
profileReady.then(profiles => {
  root.render(
    <React.StrictMode>
      <Profiles.Provider value={profiles}><App /></Profiles.Provider>
    </React.StrictMode>
  );
}).catch(() => {
  root.render(<>
    <GeistPluginHost />
    <section className="agent-unavailable" role="alert">
      <h1>Agent unavailable</h1>
      <p>We couldn’t verify this local agent. Retry the connection or open Personal.</p>
      <button className="button" onClick={() => window.location.reload()}>Retry</button>{' '}
      <button className="button button-secondary" onClick={() => switchProfile(personalKey)}>Open Personal</button>
    </section>
  </>);
});

// If you want to start measuring performance in your app, pass a function
// to log results (for example: reportWebVitals(console.log))
// or send to an analytics endpoint. Learn more: https://bit.ly/CRA-vitals
reportWebVitals();
