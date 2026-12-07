// 状态: how to reach the service, what is loaded, recent errors, logs and where data lives.

import {api, deviceLabel, html, modelOf, size, state, time} from '../lib.js';
import {button, confirmDelete, copyButton, facts, item, list, openDialog, pageHead, section} from '../ui.js';

function render(root) {
  const service = state.service;
  const endpoint = (title, url) => item({title, meta: [url ? html`<span class="id-line"><code>${url}</code>${copyButton(url)}</span>` : '未开启']});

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
    actions: [button('查看', 'log-view', {id: log.name}),
      log.deletable && button('删除', 'log-delete', {id: log.name, kind: 'danger'})],
  }));

  root.innerHTML = String(html`${pageHead('状态')}
    ${section('接口', list([endpoint('本机 API', service.url + '/v1'), endpoint('局域网 API', service.lan_url && service.lan_url + '/v1')]))}
    ${section('已加载的模型', list(loaded))}
    ${section('最近的错误', list(state.errors.map(error => item({title: time(error.time), meta: [error.message]}))))}
    ${section('日志', list(logs))}
    ${section('数据位置', list([item({title: '数据目录', meta: [html`<code>${service.data_dir}</code>`]}),
      item({title: '模型下载目录', meta: [html`<code>${service.models_dir}</code>`]})]))}`);
}

export default {
  title: '状态',
  icon: 'status',
  render,
  actions: {
    'log-view': async name => openDialog({title: name, wide: true,
      content: html`<pre class="log">${await api('logs/' + encodeURIComponent(name))}</pre>`}),
    'log-delete': name => confirmDelete({title: '删除日志', path: 'logs/' + encodeURIComponent(name), done: '已删除日志',
      question: '删除日志「' + name + '」？'}),
  },
};
