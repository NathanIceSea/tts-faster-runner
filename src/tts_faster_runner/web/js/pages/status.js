// 状态: how to reach the service, what is loaded, recent errors, logs, where data lives and the version running.

import {t} from '../i18n.js';
import {api, deviceLabel, html, modelOf, size, state, time} from '../lib.js';
import {button, confirmDelete, copyButton, facts, item, list, openDialog, pageHead, section} from '../ui.js';

function render(root) {
  const service = state.service;
  const endpoint = (title, url) => item({title, meta: [url ? html`<span class="id-line"><code>${url}</code>${copyButton(url)}</span>` : t('status.disabled')]});

  // Same names as the runtime page: the model, then its backend and the device as that backend reports it.
  const loaded = Object.entries(state.loaded).map(([device, entry]) => {
    const backend = state.backends[entry.backend];
    const found = backend?.devices.find(item => item.id === device);
    return item({title: modelOf(entry.model_id)?.name ?? entry.model_id,
      meta: [facts([backend?.label ?? entry.backend, found ? deviceLabel(found) : device])]});
  });

  const logs = state.logs.map(log => item({
    title: log.name,
    meta: [size(log.size)],
    actions: [button(t('common.view'), 'log-view', {id: log.name}),
      log.deletable && button(t('common.delete'), 'log-delete', {id: log.name, kind: 'danger'})],
  }));

  root.innerHTML = String(html`${pageHead(t('page.status'))}
    ${section(t('status.endpoints'), list([endpoint(t('status.localApi'), service.url + '/v1'), endpoint(t('status.lanApi'), service.lan_url && service.lan_url + '/v1')]))}
    ${section(t('status.loaded'), list(loaded))}
    ${section(t('status.errors'), list(state.errors.map(error => item({title: time(error.time), meta: [error.message]}))))}
    ${section(t('status.logs'), list(logs))}
    ${section(t('status.storage'), list([item({title: t('status.dataDir'), meta: [html`<code>${service.data_dir}</code>`]}),
      item({title: t('status.modelsDir'), meta: [html`<code>${service.models_dir}</code>`]})]))}
    ${section(t('status.version'), list([item({title: 'TTS Faster Runner', meta: ['v' + service.version]})]))}`);
}

export default {
  title: () => t('page.status'),
  icon: 'status',
  render,
  actions: {
    'log-view': async name => openDialog({title: name, wide: true,
      content: html`<pre class="log">${await api('logs/' + encodeURIComponent(name))}</pre>`}),
    'log-delete': name => confirmDelete({title: t('status.deleteLogTitle'), path: 'logs/' + encodeURIComponent(name),
      done: t('status.logDeleted'), question: t('status.deleteLogQuestion', {name})}),
  },
};
