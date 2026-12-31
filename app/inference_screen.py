"""Status page served by the loopback operator console while the normal UI is offline."""

STATUS_SCREEN = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Geist inference server</title>
  <style>
    body { font: 16px/1.5 system-ui; max-width: 48rem; margin: 3rem auto; padding: 1rem; }
    button { margin: .4rem; padding: .55rem; }
    output { overflow-wrap: anywhere; }
    li { margin: .5rem 0; }
  </style>
</head>
<body>
  <main>
    <h1>Inference server</h1>
    <p id="state">Loading model…</p>
    <p>Certificate fingerprint<br><output id="fingerprint"></output></p>
    <h2>Pairing requests</h2><ul id="pending"></ul>
    <h2>Paired clients</h2><ul id="paired"></ul>
    <button id="stop">Stop hosting</button>
    <p role="status" id="error"></p>
  </main>
  <script>
    const base = '/api/v1/inference-hosts';

    function showError(error) {
      document.getElementById('error').textContent = error.message;
    }

    async function post(path) {
      const response = await fetch(base + path, { method: 'POST' });
      if (!response.ok) throw new Error('The host could not complete the command.');
    }

    function renderClients(group, clients, action) {
      const list = document.getElementById(group);
      list.replaceChildren();
      for (const [code, name] of Object.entries(clients || {})) {
        const row = document.createElement('li');
        row.textContent = name + ' · ' + code + ' ';
        const button = document.createElement('button');
        button.textContent = action === 'approve' ? 'Approve' : 'Revoke';
        button.onclick = () => post('/control/' + action + '/' + code).catch(showError);
        row.append(button);
        list.append(row);
      }
    }

    async function refresh() {
      try {
        const response = await fetch(base + '/status', { cache: 'no-store' });
        if (response.ok) {
          const status = await response.json();
          if (status.state === 'normal') {
            if (status.error) {
              document.getElementById('state').textContent = status.error;
              const stop = document.getElementById('stop');
              stop.textContent = 'Return to Geist';
              stop.onclick = () => location.replace('/');
            } else {
              location.replace('/');
            }
            return;
          }
          document.getElementById('state').textContent =
            (status.tailscale ? 'Tailscale only · ' + (status.device || '') + ' · ' : '') +
            status.model + ' · ' + status.host + ':' + status.port + ' · ' +
            (status.active ? 'Generating' : status.state);
          document.getElementById('fingerprint').textContent = status.fingerprint || 'Loading…';
          renderClients('pending', status.pending, 'approve');
          renderClients('paired', status.paired, 'revoke');
        }
      } catch (error) {
        showError(error);
      }
      setTimeout(refresh, 1000);
    }

    document.getElementById('stop').onclick = () => post('/stop').catch(showError);
    refresh();
  </script>
</body>
</html>"""
