// 模型: the models in the catalog, grouped by family, with their files and what they need to run.

import {t} from '../i18n.js';
import {READY, api, backendState, dirname, html, join, libraryState, modelOf, modelState, offered, refresh, size, state,
  tone} from '../lib.js';
import {badge, button, chip, confirmDelete, facts, input, item, notice, openDialog, pageHead} from '../ui.js';

const usersOf = id => state.voices.filter(voice => voice.model_id === id).length;

function capabilities(model) {
  const kinds = model.params.map(param => ({sample: t('models.capClone'), speaker: t('models.capSpeaker')})[param.kind] ??
    (param.kind === 'text' ? (param.required ? t('models.capDesign') : t('models.capOptionalDesign')) : ''));
  const language = model.params.find(param => param.key === 'language');
  const languages = language ? (language.options.length > 3 ? t('models.languageCount', {count: language.options.length}) :
    language.options.map(option => option.label).join(t('common.listSep'))) : '';
  return [...kinds, languages];
}

// Everything the model needs to run: its backends, their frameworks and their libraries. Only backends this
// computer can run are named; a model with none says what it would need.
function runtimeLine(model) {
  const ids = model.backends.filter(offered);
  if (!ids.length) {
    const backend = state.backends[model.backends[0]];
    return backend ? html`${chip(backendState('unsupported'), 'bad')} ${backend.message}` : '';
  }
  const parts = new Map();
  for (const id of ids) {
    const backend = state.backends[id];
    const framework = backend.framework;
    parts.set('backend:' + id, [backend.label, backend.state, backendState(backend.state)]);
    parts.set('framework:' + framework.id, [framework.label, framework.state, backendState(framework.state)]);
    for (const library of backend.libraries) {
      parts.set('library:' + library.id, [library.label, library.state, libraryState(library.state)]);
    }
  }
  return join([...parts.values()].map(([label, value, text]) => html`${label} ${chip(text, tone(value))}`), ', ');
}

const STATE_TONES = {downloaded: 'ok', specified: 'ok', downloading: 'warn', failed: 'bad', missing: 'bad', damaged: 'bad'};

function modelItem(model) {
  const status = model.status;
  const id = model.id;
  const users = usersOf(id);
  let body = '';
  let actions;
  if (status.state === 'downloading') {
    const percent = Math.round(status.progress * 100);
    body = html`<div class="progress" role="progressbar" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100">
      <span style="width:${percent}%"></span></div><p class="hint">${t('models.progress', {percent})}</p>`;
    actions = button(t('models.cancelDownload'), 'model-cancel', {id});
  } else if (status.state === 'downloaded') {
    actions = button(t('common.delete'), 'model-delete', {id, kind: 'danger'});
  } else if (status.state === 'specified') {
    actions = [button(t('common.view'), 'model-view', {id}), button(t('models.changePath'), 'model-locate', {id}),
      button(t('models.removePath'), 'model-unlink', {id, kind: 'danger'})];
  } else if (status.state === 'missing') {
    body = html`<p class="error">${status.message}</p>`;
    actions = [button(t('models.changePath'), 'model-locate', {id}), button(t('models.removePath'), 'model-unlink', {id, kind: 'danger'})];
  } else {
    const retry = status.state === 'failed' || status.state === 'damaged';
    if (retry) body = html`<details class="error"><summary>${t('models.viewReason')}</summary><p>${status.message}</p></details>`;
    actions = [button(t(retry ? 'models.redownload' : 'models.download', {size: size(model.size)}), 'model-download', {id}),
      status.state === 'damaged' ? button(t('common.delete'), 'model-delete', {id, kind: 'danger'}) :
        button(t('models.locate'), 'model-locate', {id})];
  }
  return item({
    title: model.variant,
    badges: badge(modelState(status.state), STATE_TONES[status.state] ?? ''),
    meta: [facts([size(model.size), ...capabilities(model), users ? t('models.usedBy', {count: users}) : '']), runtimeLine(model)],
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
    ${pageHead(t('page.models'), html`<span class="hint">${t('models.scanHint')}</span>${button(t('models.scan'), 'model-scan')}`)}
    <div class="stack">${[...families.values()].map(family => html`<section class="card list">
      <h2 class="list-head">${family.name}</h2>${family.models.map(modelItem)}</section>`)}</div>`);
}

function locate(model) {
  const current = model.status.paths ? dirname(Object.values(model.status.paths)[0]) : '';
  openDialog({
    title: t('models.locate'),
    content: html`<p class="hint">${model.name}</p>
      ${input('path', t('models.locateField'), current, {required: true, placeholder: t('models.locatePlaceholder')})}
      <p class="hint">${t('models.requiredFiles', {files: model.files.map(file => file.path).join(t('common.listSep'))})}</p>`,
    label: t('models.useFiles'),
    submit: async data => {
      await api('models/' + model.id + '/location', 'PUT', {path: data.get('path')});
      return t('models.modelReady', {name: model.name});
    },
  });
}

function view(model) {
  const label = role => model.files.find(file => file.role === role)?.label ?? role;
  openDialog({title: model.name, content: html`<dl class="paths">${Object.entries(model.status.paths).map(([role, path]) =>
    html`<dt>${label(role)}</dt><dd><code>${path}</code></dd>`)}</dl>`});
}

// Two steps in one dialog: find the models in a folder, then use the ones picked.
function scan() {
  let found = null;
  let scanned = '';
  const {body, submitButton} = openDialog({
    title: t('models.scan'),
    content: html`${input('path', t('models.scanField'), '', {required: true, placeholder: t('models.scanPlaceholder')})}<div data-part="found"></div>`,
    label: t('models.scanAction'),
    wide: true,
    submit: async data => {
      const path = data.get('path').trim();
      if (found === null || path !== scanned) {
        submitButton.textContent = t('models.scanning');
        try {
          found = (await api('scan', 'POST', {path})).models;
        } finally {
          submitButton.textContent = t('models.scanAction');
        }
        scanned = path;
        body.querySelector('[data-part=found]').innerHTML = String(found.length ? html`<fieldset><legend>${t('models.detectedModels')}</legend>
          ${found.map(entry => html`<label class="check"><input type="checkbox" name="scan-model" value="${entry.model_id}"
            ${READY.includes(entry.state) ? '' : html`checked`}><span>${entry.name}${READY.includes(entry.state) &&
            t('models.currentState', {state: modelState(entry.state)})}<span class="path">${entry.directory}</span></span></label>`)}</fieldset>` :
          html`<p class="hint warn">${t('models.noneFound')}</p>`);
        submitButton.textContent = found.length ? t('models.useSelected') : t('models.scanAction');
        return false;
      }
      const ids = data.getAll('scan-model');
      if (!ids.length) throw new Error(t('models.selectOne'));
      const {count} = await api('scan/apply', 'POST', {path, model_ids: ids});
      return t('models.scanApplied', {count});
    },
  });
}

export default {
  title: () => t('page.models'),
  icon: 'models',
  live: true,
  render,
  actions: {
    'model-download': async id => {
      await api('models/' + id + '/download', 'POST');
      await refresh();
      notice(t('models.downloadStarted'));
    },
    'model-cancel': async id => {
      await api('models/' + id + '/download', 'DELETE');
      await refresh();
    },
    'model-delete': id => {
      confirmDelete({title: t('models.deleteTitle'), path: 'models/' + id + '/files', done: t('models.deleted'),
        question: t('models.deleteQuestion', {name: modelOf(id).name, users: usersOf(id)})});
    },
    'model-locate': id => locate(modelOf(id)),
    'model-view': id => view(modelOf(id)),
    'model-unlink': id => {
      confirmDelete({title: t('models.unlinkTitle'), path: 'models/' + id + '/location', done: t('models.unlinked'),
        label: t('models.unlinkAction'), question: t('models.unlinkQuestion', {name: modelOf(id).name, users: usersOf(id)})});
    },
    'model-scan': scan,
  },
};
