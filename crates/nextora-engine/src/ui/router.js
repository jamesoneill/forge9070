'use strict';

function createNextoraRouter(state, api, refresh, updateChat) {
  const el = id => document.getElementById(id);
  const busy = new Set(), rows = new Map();
  const pageSize = 25;
  let selectionKey = '', pageIndex = 0, latestSnapshot = null;
  const bytes = n => Number.isFinite(n) ? (n / 1048576).toFixed(1) + ' MiB' : '—';
  const number = n => Number.isFinite(n) ? n.toLocaleString() : '—';
  const phase = value => String(value || 'unknown').replace(/_/g, ' ');
  const loading = model => ['loading', 'waiting_capacity'].includes(model.state);
  function text(tag, value, className) {
    const node = document.createElement(tag);
    node.textContent = value;
    if (className) node.className = className;
    return node;
  }
  function setText(node, value) {
    if (node.textContent !== value) node.textContent = value;
  }
  function chatButtons() {
    for (const [id, row] of rows) {
      row.chat.disabled = !state.connected || el('chat-router-target').disabled || state.routerTarget === id;
      row.chat.title = state.routerTarget === id ? 'This model is selected for chat' : 'Start a conversation with this model';
    }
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
  function createRow(id) {
    const element = text('article', '', 'router-model');
    element.dataset.modelId = id;
    const details = text('div', '', 'router-model-detail');
    const name = text('strong', id);
    const status = text('p', '', 'field-help router-model-status');
    const limits = text('p', '', 'field-help router-model-limits');
    const tasks = text('p', '', 'field-help router-model-tasks');
    const memory = text('p', '', 'field-help router-model-memory');
    const plan = text('p', '', 'field-help router-model-plan');
    const lifecycle = text('p', '', 'field-help router-model-lifecycle');
    const progress = document.createElement('progress');
    progress.setAttribute('aria-label', 'Load progress for ' + id);
    const error = text('p', '', 'field-help router-model-error');
    details.append(name, status, limits, tasks, memory, plan, lifecycle, progress, error);
    const actions = text('div', '', 'chat-actions');
    const chat = text('button', 'Use in chat', 'button button-secondary');
    chat.type = 'button';
    chat.dataset.action = 'chat';
    chat.addEventListener('click', () => {
      const target = el('chat-router-target');
      if (target.disabled || !state.connected) return;
      target.value = id;
      target.dispatchEvent(new Event('change', { bubbles: true }));
      el('chat').scrollIntoView({ block: 'start' });
      el('chat-prompt').focus({ preventScroll: true });
    });
    actions.append(chat);
    const buttons = {};
    for (const [action, label] of [['preload', 'Preload'], ['unload', 'Unload']]) {
      const button = text('button', label, 'button button-secondary');
      button.type = 'button';
      button.dataset.action = action;
      button.addEventListener('click', () => operate(id, action));
      buttons[action] = button;
      actions.append(button);
    }
    element.append(details, actions);
    return { element, status, limits, tasks, memory, plan, lifecycle, progress, error, chat, ...buttons };
  }
  function updateRow(row, model, aliases) {
    const waiters = model.waiters || 0, leases = model.active_leases || 0;
    setText(row.status, phase(model.state) + ' · ' + leases + ' active requests · ' + waiters +
      ' waiting · ' + (model.loads || 0) + ' loads' + (model.pinned ? ' · pinned' : ''));
    setText(row.limits, (model.architecture ? model.architecture + ' · ' : '') + 'Context: ' + number(model.ctx) + ' tokens · Output limit: ' +
      number(model.max_tokens) + ' tokens · ' + number(model.parallel) + ' request slots');
    setText(row.tasks, aliases.length ? 'Tasks: ' + aliases.join(', ') : '');
    row.tasks.hidden = !aliases.length;
    setText(row.memory, 'Current reservations: ' + bytes(model.host_reservation_bytes) +
      ' host · ' + bytes(model.device_reservation_bytes) + ' GPU');
    const planned = model.planned_host_reservation_bytes > 0 || model.planned_device_reservation_bytes > 0;
    row.plan.hidden = !planned;
    setText(row.plan, planned ? 'Last load plan: ' + bytes(model.planned_host_reservation_bytes) +
      ' host · ' + bytes(model.planned_device_reservation_bytes) + ' GPU' : '');
    const progress = model.load_progress || {};
    const parts = [];
    if (loading(model)) {
      parts.push(phase(progress.stage || model.state));
      if (progress.message) parts.push(progress.message);
      if (Number.isFinite(progress.elapsed_seconds)) parts.push(progress.elapsed_seconds.toFixed(1) + ' s including waiting');
    } else if (model.state === 'ready' && leases === 0 && waiters === 0 && Number.isFinite(model.idle_seconds)) {
      parts.push('Idle for ' + Math.floor(model.idle_seconds) + ' s');
    }
    if (model.state === 'failed' && model.retry_after_seconds > 0) {
      parts.push('Retry available in ' + Math.ceil(model.retry_after_seconds) + ' s');
    }
    row.progress.hidden = !loading(model);
    if (Number.isFinite(progress.total) && progress.total > 0 && Number.isFinite(progress.completed)) {
      row.progress.max = progress.total;
      row.progress.value = Math.max(0, Math.min(progress.total, progress.completed));
      if (loading(model)) parts.push(number(progress.completed) + ' / ' + number(progress.total) + ' ' + (progress.unit || 'steps'));
    } else {
      row.progress.removeAttribute('value');
      row.progress.max = 1;
    }
    setText(row.lifecycle, parts.join(' · '));
    row.lifecycle.hidden = !parts.length;
    setText(row.error, model.last_error || '');
    row.error.hidden = !model.last_error;
    const unavailable = !state.connected || busy.has(model.id) || loading(model) || model.state === 'evicting';
    row.preload.disabled = unavailable || model.state === 'ready' || model.retry_after_seconds > 0;
    row.unload.disabled = unavailable || model.state !== 'ready' || leases > 0 || waiters > 0;
    row.unload.title = leases > 0 || waiters > 0 ? 'Active or waiting requests protect this model' : 'Release this idle model';
  }
  function memberships(snapshot) {
    const ids = new Set((snapshot.models || []).map(model => model.id));
    const result = new Map([...ids].map(id => [id, []]));
    for (const [alias, targets] of Object.entries(snapshot.aliases || {})) {
      // A concrete ID wins a name collision, just as it does in the request API.
      if (ids.has(alias)) continue;
      for (const id of targets) if (result.has(id)) result.get(id).push(alias);
    }
    if (snapshot.default_model && !ids.has('auto') && !Object.hasOwn(snapshot.aliases || {}, 'auto')) {
      result.get(snapshot.default_model)?.push('auto');
    }
    return result;
  }
  function renderModels(snapshot) {
    if (!snapshot) return;
    const models = snapshot.models || [];
    const tasks = memberships(snapshot);
    const query = el('router-search').value.trim().toLowerCase();
    const filter = el('router-state').value;
    const matching = models.filter(model => (filter === 'all' || model.state === filter) &&
      (!query || model.id.toLowerCase().includes(query) ||
        (tasks.get(model.id) || []).some(alias => alias.toLowerCase().includes(query))));
    const pages = Math.max(1, Math.ceil(matching.length / pageSize));
    pageIndex = Math.max(0, Math.min(pageIndex, pages - 1));
    const start = pageIndex * pageSize, visible = matching.slice(start, start + pageSize);
    const ids = new Set(visible.map(model => model.id));
    const focused = document.activeElement;
    const hadRowFocus = el('router-models').contains(focused);
    for (const [id, row] of rows) {
      if (!ids.has(id)) { row.element.remove(); rows.delete(id); }
    }
    let cursor = el('router-models').firstElementChild;
    for (const model of visible) {
      let row = rows.get(model.id);
      if (!row) { row = createRow(model.id); rows.set(model.id, row); }
      updateRow(row, model, tasks.get(model.id) || []);
      // Retain nodes in their existing order, including focused action buttons.
      if (row.element === cursor) cursor = cursor.nextElementSibling;
      else el('router-models').insertBefore(row.element, cursor);
    }
    if (hadRowFocus && !focused.isConnected) el('router-search').focus({ preventScroll: true });
    setText(el('router-results'), matching.length ? 'Showing ' + (start + 1) + '–' +
      (start + visible.length) + ' of ' + matching.length + ' models' : 'No models match these filters.');
    el('router-empty').hidden = matching.length > 0;
    el('router-pagination').hidden = pages === 1;
    setText(el('router-page'), 'Page ' + (pageIndex + 1) + ' of ' + pages);
    el('router-previous').disabled = pageIndex === 0;
    el('router-next').disabled = pageIndex + 1 >= pages;
    el('router-reset').disabled = !query && filter === 'all';
    chatButtons();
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
    latestSnapshot = snapshot;
    const models = snapshot.models || [];
    const aliases = Object.keys(snapshot.aliases || {}).filter(id => !models.some(model => model.id === id));
    if (snapshot.default_model && !aliases.includes('auto') && !models.some(m => m.id === 'auto')) aliases.unshift('auto');
    const options = [...aliases.map(id => ({ id, label: id + ' · task route' })), ...models.map(m => ({ id: m.id, label: m.id }))];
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
    setText(el('router-summary'), models.length + ' registered · ' + (snapshot.resident_models || 0) +
      ' resident · ' + (snapshot.loading || 0) + ' loading · ' + (snapshot.waiters || 0) + ' waiting');
    const memory = snapshot.memory || {};
    setText(el('router-memory'), 'Host reservations: ' + bytes(memory.host_reserved_bytes) + ' / ' +
      bytes(memory.host_budget_bytes) + ' · GPU reservations: ' + bytes(memory.device_reserved_bytes) +
      ' / ' + bytes(memory.device_budget_bytes) + '. Reservations include request-state capacity; they are not process RAM measurements.');
    renderModels(snapshot);
  }
  el('chat-router-target').addEventListener('change', event => {
    state.routerTarget = event.target.value;
    updateChat();
    chatButtons();
  });
  // Chat owns request/benchmark busy state. Follow its selector rather than
  // creating a second, potentially stale copy of that state in the registry.
  new MutationObserver(chatButtons).observe(el('chat-router-target'), {
    attributes: true, attributeFilter: ['disabled'],
  });
  for (const id of ['router-search', 'router-state']) {
    el(id).addEventListener(id === 'router-search' ? 'input' : 'change', () => {
      pageIndex = 0;
      renderModels(latestSnapshot);
    });
  }
  el('router-reset').addEventListener('click', () => {
    el('router-search').value = '';
    el('router-state').value = 'all';
    pageIndex = 0;
    renderModels(latestSnapshot);
    el('router-search').focus();
  });
  for (const [id, direction] of [['router-previous', -1], ['router-next', 1]]) {
    el(id).addEventListener('click', () => { pageIndex += direction; renderModels(latestSnapshot); });
  }
  return { render };
}
