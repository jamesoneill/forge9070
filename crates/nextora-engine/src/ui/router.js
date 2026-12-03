'use strict';

function createNextoraRouter(state, api, refresh, updateChat) {
  const el = id => document.getElementById(id);
  const busy = new Set();
  let selectionKey = '';
  const bytes = n => Number.isFinite(n) ? (n / 1048576).toFixed(1) + ' MiB' : '—';
  function text(tag, value, className) {
    const node = document.createElement(tag);
    node.textContent = value;
    if (className) node.className = className;
    return node;
  }
  async function operate(id, action) {
    busy.add(id);
    render(state.status?.router);
    el('router-message').textContent = action === 'preload' ? 'Loading ' + id + '…' : 'Unloading ' + id + '…';
    try {
      await api('/api/router/' + action, {
        body: { model: id },
        timeout: ((state.config?.settings?.queue_timeout_secs || 120) + 5) * 1000,
      });
      el('router-message').textContent = id + (action === 'preload' ? ' is ready.' : ' was unloaded.');
    } catch (error) {
      el('router-message').textContent = error.message;
    } finally {
      busy.delete(id);
      await refresh(true);
      render(state.status?.router);
    }
  }
  function render(snapshot) {
    const enabled = !!state.config?.router_enabled;
    el('router').hidden = !enabled;
    el('router-nav').hidden = !enabled;
    el('chat-router-field').hidden = !enabled;
    // Single-model administration changes the whole service. Registry mode
    // offers residency operations instead, while settings remain file-owned.
    for (const id of ['tuning', 'hub', 'models', 'configuration']) el(id).hidden = enabled;
    const profile = document.querySelector('.profile-card');
    if (profile) profile.hidden = enabled;
    for (const link of document.querySelectorAll('.nav-link')) {
      if (['#hub', '#configuration'].includes(link.getAttribute('href'))) link.hidden = enabled;
    }
    if (!enabled || !snapshot) return;
    const models = snapshot.models || [];
    const aliases = Object.keys(snapshot.aliases || {}).filter(id => !models.some(model => model.id === id));
    const decision = snapshot.decision;
    if (decision?.alias && !aliases.includes(decision.alias)) aliases.unshift(decision.alias);
    if (snapshot.default_model && !aliases.includes('auto') && !models.some(m => m.id === 'auto')) aliases.unshift('auto');
    const options = [...aliases.map(id => ({ id, label: id + (id === decision?.alias ? ' · automatic decision' : ' · task route') })),
      ...models.filter(m => m.id !== decision?.model).map(m => ({ id: m.id, label: m.id }))];
    const key = JSON.stringify(options);
    if (key !== selectionKey) {
      selectionKey = key;
      el('chat-router-target').replaceChildren(...options.map(item => {
        const option = text('option', item.label); option.value = item.id; return option;
      }));
    }
    if (!options.some(item => item.id === state.routerTarget)) {
      state.routerTarget = snapshot.default_model || options[0]?.id || null;
    }
    el('chat-router-target').value = state.routerTarget || '';
    el('router-summary').textContent = `${models.length} registered · ${snapshot.resident_models || 0} resident · ${snapshot.loading || 0} loading · ${snapshot.waiters || 0} waiting`;
    const memory = snapshot.memory || {};
    el('router-memory').textContent = `Host reservations: ${bytes(memory.host_reserved_bytes)} / ${bytes(memory.host_budget_bytes)} · GPU reservations: ${bytes(memory.device_reserved_bytes)} / ${bytes(memory.device_budget_bytes)}. Reservations include request-state capacity; they are not process RAM measurements.`;
    el('router-models').replaceChildren(...models.map(model => {
      const row = text('article', '', 'router-model');
      const details = text('div', '', 'router-model-detail');
      details.append(text('strong', model.id), text('p', `${model.state} · ${model.active_leases || 0} requests · ${model.loads || 0} loads${model.pinned ? ' · pinned' : ''}`, 'field-help'));
      if (model.last_error) details.append(text('p', model.last_error, 'field-help'));
      const actions = text('div', '', 'chat-actions');
      for (const [action, label] of [['preload', 'Preload'], ['unload', 'Unload']]) {
        const button = text('button', label, 'button button-secondary');
        button.type = 'button';
        button.disabled = !state.connected || busy.has(model.id) || model.state === 'loading' ||
          (action === 'preload' ? model.state === 'ready' : model.state !== 'ready' || model.active_leases > 0);
        button.addEventListener('click', () => operate(model.id, action));
        actions.append(button);
      }
      row.append(details, actions);
      return row;
    }));
  }
  el('chat-router-target').addEventListener('change', event => {
    state.routerTarget = event.target.value;
    updateChat();
  });
  return { render };
}
