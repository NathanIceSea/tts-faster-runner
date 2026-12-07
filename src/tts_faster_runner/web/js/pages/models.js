// 模型: the models in the catalog, grouped by family, with their files and what they need to run.

import {BACKEND_STATES, MODEL_STATES, READY, api, dirname, html, join, modelOf, refresh, size, state,
  tone} from '../lib.js';
import {badge, button, chip, confirmDelete, facts, input, item, notice, openDialog, pageHead} from '../ui.js';

const usersOf = id => state.voices.filter(voice => voice.model_id === id).length;

function capabilities(model) {
  const kinds = model.params.map(param => ({sample: '参考音克隆', speaker: '内置音色'})[param.kind] ??
    (param.kind === 'text' ? (param.required ? '声音描述' : '可选声音描述') : ''));
  const language = model.params.find(param => param.key === 'language');
  const languages = language ? (language.options.length > 3 ? language.options.length + ' 种语言' :
    language.options.map(option => option.label).join('、')) : '';
  return [...kinds, languages];
}

// Everything the model needs to run: its backends, their frameworks and their libraries.
function runtimeLine(model) {
  const parts = new Map();
  for (const id of model.backends) {
    const backend = state.backends[id];
    if (!backend) continue;
    const framework = backend.framework;
    parts.set('backend:' + id, [backend.label, backend.state, BACKEND_STATES[backend.state]]);
    parts.set('framework:' + framework.id, [framework.label, framework.state, BACKEND_STATES[framework.state]]);
    for (const library of backend.libraries) {
      parts.set('library:' + library.id, [library.label, library.state, library.state === 'ready' ? '已安装' : '缺失']);
    }
  }
  return join([...parts.values()].map(([label, value, text]) => html`${label} ${chip(text, tone(value))}`), ', ');
}

const STATE_TONES = {downloaded: 'ok', specified: 'ok', downloading: 'warn', failed: 'bad', missing: 'bad'};

function modelItem(model) {
  const status = model.status;
  const id = model.id;
  const users = usersOf(id);
  let body = '';
  let actions;
  if (status.state === 'downloading') {
    const percent = Math.round(status.progress * 100);
    body = html`<div class="progress" role="progressbar" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100">
      <span style="width:${percent}%"></span></div><p class="hint">已完成 ${percent}%</p>`;
    actions = button('取消下载', 'model-cancel', {id});
  } else if (status.state === 'downloaded') {
    actions = button('删除', 'model-delete', {id, kind: 'danger'});
  } else if (status.state === 'specified') {
    actions = [button('查看', 'model-view', {id}), button('修改路径', 'model-locate', {id}),
      button('移除路径', 'model-unlink', {id, kind: 'danger'})];
  } else if (status.state === 'missing') {
    body = html`<p class="error">找不到：${status.missing.join('、')}</p>`;
    actions = [button('修改路径', 'model-locate', {id}), button('移除路径', 'model-unlink', {id, kind: 'danger'})];
  } else {
    if (status.state === 'failed') body = html`<details class="error"><summary>查看原因</summary><p>${status.message}</p></details>`;
    actions = [button((status.state === 'failed' ? '重新下载' : '下载') + ' (' + size(model.size) + ')', 'model-download', {id}),
      button('指定文件', 'model-locate', {id})];
  }
  return item({
    title: model.variant,
    badges: badge(MODEL_STATES[status.state], STATE_TONES[status.state] ?? ''),
    meta: [facts([size(model.size), ...capabilities(model), users ? users + ' 条语音在用' : '']), runtimeLine(model)],
    body,
    actions,
  });
}

function render(root) {
  const families = new Map();
  for (const model of state.models) {
    if (!families.has(model.family)) families.set(model.family, {name: model.family_name, models: []});
    families.get(model.family).models.push(model);
  }
  root.innerHTML = String(html`
    ${pageHead('模型', html`<span class="hint">已有本地模型文件时，可以批量识别并使用</span>${button('批量识别本地目录', 'model-scan')}`)}
    <div class="stack">${[...families.values()].map(family => html`<section class="card list">
      <h2 class="list-head">${family.name}</h2>${family.models.map(modelItem)}</section>`)}</div>`);
}

function locate(model) {
  const current = model.status.paths ? dirname(Object.values(model.status.paths)[0]) : '';
  openDialog({
    title: '指定文件',
    content: html`<p class="hint">${model.name}</p>
      ${input('path', '模型文件所在目录或文件路径', current, {required: true, placeholder: '例如 D:\\TTS\\Models\\Qwen3-TTS'})}
      <p class="hint">需要的文件：${model.files.map(file => file.path).join('、')}</p>`,
    label: '使用这些文件',
    submit: async data => {
      await api('models/' + model.id + '/location', 'PUT', {path: data.get('path')});
      return '「' + model.name + '」已就绪';
    },
  });
}

const FILE_ROLES = {talker: '模型权重', codec: '12Hz tokenizer', weights: '模型权重', config: '配置文件', voices: '音色目录'};

function view(model) {
  openDialog({title: model.name, content: html`<dl class="paths">${Object.entries(model.status.paths).map(([role, path]) =>
    html`<dt>${FILE_ROLES[role] ?? role}</dt><dd><code>${path}</code></dd>`)}</dl>`});
}

// Two steps in one dialog: find the models in a folder, then use the ones picked.
function scan() {
  let found = null;
  let scanned = '';
  const {body, submitButton} = openDialog({
    title: '批量识别本地目录',
    content: html`${input('path', '目录', '', {required: true, placeholder: '例如 D:\\TTS\\Models'})}<div data-part="found"></div>`,
    label: '识别',
    wide: true,
    submit: async data => {
      const path = data.get('path').trim();
      if (found === null || path !== scanned) {
        submitButton.textContent = '正在识别…';
        try {
          found = (await api('scan', 'POST', {path})).models;
        } finally {
          submitButton.textContent = '识别';
        }
        scanned = path;
        body.querySelector('[data-part=found]').innerHTML = String(found.length ? html`<fieldset><legend>识别到的模型</legend>
          ${found.map(entry => html`<label class="check"><input type="checkbox" name="scan-model" value="${entry.model_id}"
            ${READY.includes(entry.state) ? '' : html`checked`}><span>${entry.name}${READY.includes(entry.state) &&
            '（当前：' + MODEL_STATES[entry.state] + '）'}<span class="path">${entry.directory}</span></span></label>`)}</fieldset>` :
          html`<p class="hint warn">这个目录里没有找到清单中的模型</p>`);
        submitButton.textContent = found.length ? '使用选中的文件' : '识别';
        return false;
      }
      const ids = data.getAll('scan-model');
      if (!ids.length) throw new Error('请至少选择一个模型。');
      const {count} = await api('scan/apply', 'POST', {path, model_ids: ids});
      return '已使用 ' + count + ' 个模型的本地文件';
    },
  });
}

export default {
  title: '模型',
  icon: 'models',
  live: true,
  render,
  actions: {
    'model-download': async id => {
      await api('models/' + id + '/download', 'POST');
      await refresh();
      notice('已开始下载');
    },
    'model-cancel': async id => {
      await api('models/' + id + '/download', 'DELETE');
      await refresh();
    },
    'model-delete': id => {
      const users = usersOf(id);
      confirmDelete({title: '删除模型文件', path: 'models/' + id + '/files', done: '已删除模型文件',
        question: '删除「' + modelOf(id).name + '」已下载的文件？' + (users ? users + ' 条语音会变为不可用。' : '') +
          '其他模型仍要用的共享文件会保留。'});
    },
    'model-locate': id => locate(modelOf(id)),
    'model-view': id => view(modelOf(id)),
    'model-unlink': id => {
      const users = usersOf(id);
      confirmDelete({title: '移除路径', path: 'models/' + id + '/location', done: '已移除路径', label: '移除',
        question: '移除「' + modelOf(id).name + '」的路径？文件本身不会删除。' + (users ? users + ' 条语音会变为不可用。' : '')});
    },
    'model-scan': scan,
  },
};
