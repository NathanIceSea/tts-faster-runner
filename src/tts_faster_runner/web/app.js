
'use strict';

const section = document.querySelector('#page');
const dialog = document.querySelector('#dialog');
const form = document.querySelector('#form');
const fields = document.querySelector('#fields');
const save = document.querySelector('#save');
const errorBox = document.querySelector('#form-error');
const status = document.querySelector('#connection');
const titles = {models: '模型', voices: '语音', samples: '样本库', preview: '试听与生成', service: '服务'};
const kinds = {'qwen-clone': '参考音克隆', 'qwen-preset': '内置音色', 'qwen-design': '声音设计', 'kokoro-preset': '内置音色'};
const languages = {'zh': '普通话', 'en': '英语', 'en-US': '美式英语', 'en-GB': '英式英语', 'ja': '日语', 'ko': '韩语', 'de': '德语', 'fr': '法语', 'ru': '俄语', 'pt': '葡萄牙语', 'es': '西班牙语', 'it': '意大利语'};
const kokoroLanguages = {af: 'en-US', am: 'en-US', bf: 'en-GB', bm: 'en-GB', zf: 'zh', zm: 'zh'};
const names = {samples: '样本', recipes: '语音配置', runtimes: '运行配置', voices: '语音'};
let state;
let tab = 'voices';
let noticeTimer;
let onSave;
let onClose;
let previewBusy = false;
let previewResult;
let previewInitial;

const page = () => Object.hasOwn(titles, location.hash.slice(1)) ? location.hash.slice(1) : 'models';
const modelFor = runtime => state.models.find(model => model.id === runtime?.model_id);
const find = (table, id) => state[table].find(row => row.id === id);
const audioURL = id => '/admin/api/samples/' + encodeURIComponent(id) + '/audio';
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, letter => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[letter]);

async function api(path, method = 'GET', body) {
  const opts = {method};
  if (body instanceof FormData) {
    opts.body = body;
  } else if (body !== undefined) {
    opts.headers = {'Content-Type': 'application/json'};
    opts.body = JSON.stringify(body);
  }
  const result = await fetch('/admin/api/' + path, opts);
  if (!result.ok) {
    const payload = await result.json().catch(() => ({}));
    throw new Error(payload.error?.message || '请求失败，请重试。');
  }
  return result.status === 204 ? undefined : result.json();
}

function notice(message, bad = false) {
  const node = document.querySelector('#notice');
  node.textContent = message;
  node.classList.toggle('bad', bad);
  node.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { node.hidden = true; }, 5000);
}

function button(label, action, id = '', classes = '', disabled = false) {
  return '<button type="button" data-action="' + action + '" data-id="' + escapeHTML(id) +
    '" class="' + classes + '"' + (disabled ? ' disabled' : '') + '>' + label + '</button>';
}

function title(heading, actions = '') {
  return '<header class="page-header"><h1>' + heading + '</h1>' +
    (actions ? '<div class="actions">' + actions + '</div>' : '') + '</header>';
}

const panel = content => '<div class="panel">' + content + '</div>';
const empty = message => panel('<p class="empty">' + message + '</p>');

function row(name, summary, actions, details = '') {
  return '<article class="row"><div><h3>' + escapeHTML(name) + '</h3>' +
    (summary ? '<p class="muted">' + escapeHTML(summary) + '</p>' : '') + details +
    '</div><div class="actions">' + actions + '</div></article>';
}

function selectField(name, label, choices, value) {
  const options = choices.length ? choices : [['', '暂无可选项']];
  return '<label>' + label + '<select aria-label="' + escapeHTML(label) + '" required name="' + name + '">' + options.map(([id, text]) =>
    '<option value="' + escapeHTML(id) + '"' + (id === value ? ' selected' : '') + '>' +
    escapeHTML(text) + '</option>').join('') + '</select></label>';
}

function inputField(name, label, value = '', placeholder = '') {
  return '<label>' + label + '<input name="' + name + '" value="' + escapeHTML(value) +
    '" placeholder="' + escapeHTML(placeholder) + '" required></label>';
}

function textField(name, label, value = '', required = false) {
  return '<label>' + label + '<textarea name="' + name + '" maxlength="4096"' +
    (required ? ' required' : '') + '>' + escapeHTML(value) + '</textarea></label>';
}

function modelPage() {
  const entries = state.models.map(model => {
    const configs = state.runtimes.filter(config => config.model_id === model.id);
    const download = state.downloads[model.id];
    const pending = ['queued', 'running'].includes(download?.status);
    const badge = pending ? (download.status === 'queued' ? '排队中' : '下载中') : configs.length ? '已配置' : '待配置';
    const format = model.adapter === 'kokoro' ? 'PyTorch · Misaki' : 'GGUF ' + model.quantization + ' · CUDA';
    return '<article class="model panel"><div><div><h2>' + escapeHTML(model.name) + '</h2><p class="muted">' +
      kinds[model.recipe_kind] + ' · ' + format + '</p></div><span class="badge' + (configs.length ? '' : ' neutral') +
      '">' + badge + '</span></div>' +
      (download?.status === 'failed' ? '<details class="error"><summary>查看下载错误</summary><p>' + escapeHTML(download.message) + '</p></details>' : '') +
      '<div class="actions">' + button(download?.status === 'failed' ? '重试下载' : '下载模型', 'download', model.id, '', pending) +
      button('使用本地文件', 'add-runtime', model.id) + '</div></article>';
  }).join('');
  const configs = state.runtimes.map(runtime => row(runtime.name, runtime.device + ' · ' + runtime.directory,
    button('编辑', 'edit-runtime', runtime.id) + button('试听', 'test-runtime', runtime.id) +
    button('删除', 'delete-runtime', runtime.id, 'danger'))).join('');
  section.innerHTML = title('模型') + '<div class="stack"><div class="model-grid">' + entries + '</div><h2>运行配置</h2>' +
    (configs ? panel(configs) : empty('下载模型或选择本地文件后，即可创建运行配置。')) + '</div>';
}

function voicesPage() {
  const config = tab === 'recipes';
  const content = config ? state.recipes.map(recipe => row(recipe.name, [
    kinds[recipe.kind], languages[recipe.language], recipe.speaker || find('samples', recipe.sample_id)?.name,
  ].filter(Boolean).join(' · '),
  button('编辑', 'edit-recipe', recipe.id) + button('删除', 'delete-recipe', recipe.id, 'danger'))) :
    state.voices.map(voice => row(voice.name, [
      modelFor(find('runtimes', voice.runtime_id))?.name, find('recipes', voice.recipe_id)?.name,
    ].filter(Boolean).join(' · '), button('试听', 'test-voice', voice.id) + button('复制 ID', 'copy-voice', voice.id) +
      button('编辑', 'edit-voice', voice.id) + button('删除', 'delete-voice', voice.id, 'danger')));
  section.innerHTML = title('语音', button(config ? '新建语音配置' : '发布语音', config ? 'add-recipe' : 'add-voice',
    '', 'primary', !state.runtimes.length)) +
    '<div class="tabs" aria-label="语音类型"><button type="button" data-action="tab" data-id="voices" aria-pressed="' + !config +
    '">已发布语音</button><button type="button" data-action="tab" data-id="recipes" aria-pressed="' + config +
    '">语音配置</button></div>' +
    (content.length ? panel(content.join('')) : empty(config ? '选择模型后创建语音配置。' : '发布后，插件可通过语音 ID 调用。'));
}

function sampleAudio(sample) {
  return '<audio controls preload="none" src="' + audioURL(sample.id) + '"></audio>';
}

function samplesPage() {
  const content = state.samples.map(sample => {
    const source = sample.source === 'recorded' ? '录制' : sample.source === 'uploaded' ? '上传' : '生成';
    const transcript = sample.transcript ? '<details><summary>逐字稿</summary><p>' + escapeHTML(sample.transcript) + '</p></details>' : '';
    return row(sample.name, source + ' · ' + (languages[sample.language] || sample.language),
      button('用作参考音', 'use-sample', sample.id) + button('编辑', 'edit-sample', sample.id) +
      button('删除', 'delete-sample', sample.id, 'danger'), sampleAudio(sample) + transcript);
  });
  section.innerHTML = title('样本库', button('录制样本', 'record') + button('上传 WAV', 'upload', '', 'primary')) +
    (content.length ? panel(content.join('')) : empty('上传、录制或生成的样本会保存在这里。'));
}

function servicePage() {
  const info = state.service;
  section.innerHTML = title('服务') + panel(
    row('本机 API', info.url + '/v1', button('复制地址', 'copy-url', info.url + '/v1')) +
    row('局域网 API', info.lan_url ? info.lan_url + '/v1' : '未开启', info.lan_url ? button('复制地址', 'copy-url', info.lan_url + '/v1') : '') +
    row('数据目录', info.data_dir, '') + row('模型下载目录', info.models_dir, ''));
}

function recipeCompatible(recipe, runtime) {
  const model = modelFor(runtime);
  return model && recipe.kind === model.recipe_kind && model.languages.includes(recipe.language) &&
    (!recipe.instructions || model.instructions) && (!recipe.speaker || runtime.speakers.includes(recipe.speaker));
}

function runtimePicker(target, runtimes, runtimeId, onChange) {
  const modelIds = new Set(runtimes.map(runtime => runtime.model_id));
  const options = state.models.filter(model => modelIds.has(model.id)).map(model => [model.id, model.name]);
  target.innerHTML = selectField('model_id', '模型', options, modelFor(find('runtimes', runtimeId))?.id) +
    '<div class="fields" data-runtime-options></div>';
  const model = target.querySelector('[name=model_id]');
  const list = target.querySelector('[data-runtime-options]');
  const update = () => {
    const choices = runtimes.filter(runtime => runtime.model_id === model.value);
    list.innerHTML = selectField('runtime_id', '运行配置', choices.map(runtime => [runtime.id, runtime.name]), runtimeId);
    const runtime = list.querySelector('select');
    const changed = () => onChange(find('runtimes', runtime.value));
    runtime.addEventListener('change', changed);
    changed();
  };
  model.addEventListener('change', update);
  update();
}

function recipeFields(target, runtime, recipe = {}, sampleId = '', withName = true) {
  const model = modelFor(runtime);
  if (!model) {
    target.innerHTML = '';
    return;
  }
  const language = model.languages.includes(recipe.language) ? recipe.language : model.languages[0];
  target.innerHTML = (withName ? inputField('name', '语音配置名称', recipe.name) : '') +
    selectField('language', '语言', model.languages.map(code => [code, languages[code] || code]), language) +
    '<div id="speaker-field"></div>' +
    (model.instructions ? textField('instructions', '声音描述', recipe.instructions, model.recipe_kind === 'qwen-design') : '') +
    (model.recipe_kind === 'qwen-clone' ?
      selectField('sample_id', '参考音', state.samples.map(sample => [sample.id, sample.name]), sampleId || recipe.sample_id) +
      '<label class="check"><input type="checkbox" name="speaker_only"' + (recipe.speaker_only ? ' checked' : '') +
      '> 仅使用音色 <span title="关闭时会结合参考音的逐字稿。">ⓘ</span></label>' : '');
  const langSelect = target.querySelector('[name=language]');
  const showSpeakers = () => {
    if (!model.recipe_kind.endsWith('-preset')) return;
    const allowed = runtime.speakers.filter(name => model.adapter !== 'kokoro' || kokoroLanguages[name.slice(0, 2)] === langSelect.value);
    target.querySelector('#speaker-field').innerHTML = selectField('speaker', '内置音色', allowed.map(id => [id, id]), recipe.speaker);
  };
  showSpeakers();
  langSelect.addEventListener('change', showSpeakers);
}

function getRecipe(data, runtime) {
  return {
    name: data.get('name') || '临时语音配置', kind: modelFor(runtime).recipe_kind, language: data.get('language'),
    speaker: data.get('speaker') || '', instructions: data.get('instructions') || '',
    sample_id: data.get('sample_id') || null, speaker_only: data.has('speaker_only'),
  };
}

function previewPage() {
  section.innerHTML = title('试听与生成') + '<div class="stack form-block"><div class="panel panel-pad"><form id="preview-form">' +
    selectField('mode', '来源', (state.voices.length ? [['published', '已发布语音']] : []).concat([['runtime', '模型与运行配置']]), previewInitial?.mode) +
    '<div class="fields" id="preview-source"></div>' + textField('input', '朗读文本', '', true) +
    inputField('name', '样本名称', '试听样本') + '<div class="actions"><button type="submit" class="primary">生成样本</button></div>' +
    '<p class="error" role="alert" hidden></p></form></div><div id="preview-result"></div></div>';
  const editor = section.querySelector('form');
  const source = editor.querySelector('#preview-source');
  const renderSource = () => {
    if (editor.elements.mode.value === 'published') {
      source.innerHTML = selectField('voice_id', '语音', state.voices.map(row => [row.id, row.name]), previewInitial?.voiceId);
      return;
    }
    source.innerHTML = '<div id="preview-runtime" class="fields"></div><div id="preview-config" class="fields"></div>';
    const renderRuntime = runtime => {
      const target = source.querySelector('#preview-config');
      const choices = runtime ? state.recipes.filter(recipe => recipeCompatible(recipe, runtime)) : [];
      target.innerHTML = runtime ? selectField('config_mode', '语音配置', [['draft', '调整参数'], ...choices.map(recipe => [recipe.id, recipe.name])]) +
        '<div class="fields" id="preview-fields"></div>' : '';
      if (!runtime) return;
      const renderDraft = () => recipeFields(target.querySelector('#preview-fields'),
        editor.elements.config_mode.value === 'draft' ? runtime : null, {}, '', false);
      editor.elements.config_mode.addEventListener('change', renderDraft);
      renderDraft();
    };
    runtimePicker(source.querySelector('#preview-runtime'), state.runtimes, previewInitial?.runtimeId, renderRuntime);
  };
  editor.elements.mode.addEventListener('change', renderSource);
  renderSource();
  previewInitial = null;
  showPreviewResult();
  editor.addEventListener('submit', async event => {
    event.preventDefault();
    if (previewBusy) return;
    const data = new FormData(editor);
    const problem = editor.querySelector('.error');
    const submit = editor.querySelector('[type=submit]');
    const payload = {input: data.get('input'), name: data.get('name')};
    if (data.get('mode') === 'published') {
      payload.voice_id = data.get('voice_id');
    } else {
      payload.runtime_id = data.get('runtime_id');
      if (data.get('config_mode') === 'draft') {
        payload.recipe = getRecipe(data, find('runtimes', payload.runtime_id));
      } else {
        payload.recipe_id = data.get('config_mode');
      }
    }
    problem.hidden = true;
    previewBusy = true;
    submit.disabled = true;
    submit.textContent = '正在生成…';
    try {
      previewResult = await api('preview', 'POST', payload);
      state = await api('state');
      showPreviewResult();
      notice('已保存到样本库。');
    } catch (error) {
      problem.textContent = error.message;
      problem.hidden = false;
    } finally {
      previewBusy = false;
      submit.disabled = false;
      submit.textContent = '生成样本';
    }
  });
}

function showPreviewResult() {
  const result = section.querySelector('#preview-result');
  if (!result || !previewResult) return;
  const {sample, rtf} = previewResult;
  result.innerHTML = panel(row(sample.name, Number.isFinite(rtf) ? ('RTF ' + rtf.toFixed(2)) : '已保存到样本库',
    button('用作参考音', 'use-sample', sample.id), sampleAudio(sample)));
}

function draw() {
  document.querySelectorAll('[data-page]').forEach(link => {
    if (link.dataset.page === page()) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  if (state) ({models: modelPage, voices: voicesPage, samples: samplesPage, preview: previewPage, service: servicePage})[page()]();
}

async function refresh(render = true) {
  state = await api('state');
  status.textContent = '服务已连接';
  document.querySelector('#status-dot').classList.add('online');
  if (render) draw();
}

function showDialog(heading, html, handler, label = '保存', cleanup = null) {
  document.querySelector('#dialog-title').textContent = heading;
  fields.innerHTML = html;
  errorBox.hidden = true;
  save.textContent = label;
  save.disabled = false;
  onSave = handler;
  onClose = cleanup;
  dialog.showModal();
}

function editRuntime(model, runtime) {
  showDialog(runtime ? '编辑运行配置' : '使用本地文件',
    '<p class="muted">' + escapeHTML(model.files.join(' · ')) +
    (model.adapter === 'kokoro' ? ' · voices/' : '') + '</p>' +
    inputField('name', '运行配置名称', runtime?.name || model.name) +
    inputField('directory', '模型目录', runtime?.directory, state.service.models_dir) +
    inputField('device', '设备', runtime?.device || model.default_device, model.default_device),
    data => api('runtimes' + (runtime ? '/' + runtime.id : ''), runtime ? 'PUT' : 'POST', {
      name: data.get('name'), model_id: model.id, directory: data.get('directory'), device: data.get('device'),
    }));
}

function downloadModel(model) {
  showDialog('下载 ' + model.name, inputField('device', '设备', model.default_device),
    data => api('downloads', 'POST', {model_id: model.id, device: data.get('device')}), '下载');
}

function editRecipe(recipe, sampleId = '', runtimeId) {
  let runtimes = state.runtimes;
  if (sampleId) runtimes = runtimes.filter(runtime => modelFor(runtime).recipe_kind === 'qwen-clone');
  if (recipe) runtimes = runtimes.filter(runtime => modelFor(runtime).recipe_kind === recipe.kind);
  if (!runtimes.length) {
    notice(sampleId ? '请先在模型页配置 Qwen3-TTS Base。' : '请先添加可用的运行配置。', true);
    return;
  }
  const sameKind = runtimeId || runtimes.find(runtime => recipe && recipeCompatible(recipe, runtime))?.id;
  showDialog(recipe ? '编辑语音配置' : '新建语音配置',
    '<div class="fields" id="recipe-runtime"></div><div class="fields" id="recipe-fields"></div>',
    async data => {
      await api('recipes' + (recipe ? '/' + recipe.id : ''), recipe ? 'PUT' : 'POST',
        getRecipe(data, find('runtimes', data.get('runtime_id'))));
      if (sampleId) {
        tab = 'recipes';
        location.hash = 'voices';
      }
    });
  runtimePicker(fields.querySelector('#recipe-runtime'), runtimes, sameKind,
    runtime => recipeFields(fields.querySelector('#recipe-fields'), runtime, recipe, sampleId));
}

function editVoice(voice) {
  showDialog(voice ? '编辑语音' : '发布语音',
    inputField('name', '语音名称', voice?.name) + '<div class="fields" id="voice-runtime"></div><div id="voice-config"></div>',
    data => api('voices' + (voice ? '/' + voice.id : ''), voice ? 'PUT' : 'POST',
      {name: data.get('name'), runtime_id: data.get('runtime_id'), recipe_id: data.get('recipe_id')}),
    voice ? '保存' : '发布');
  const update = runtime => {
    const choices = state.recipes.filter(recipe => recipeCompatible(recipe, runtime));
    fields.querySelector('#voice-config').innerHTML = selectField('recipe_id', '语音配置', choices.map(recipe => [recipe.id, recipe.name]), voice?.recipe_id) +
      (choices.length ? '' : '<p class="muted">为所选模型创建一份语音配置后即可发布。</p>');
  };
  runtimePicker(fields.querySelector('#voice-runtime'), state.runtimes, voice?.runtime_id, update);
}

function sampleFields(sample) {
  return inputField('name', '样本名称', sample?.name) +
    selectField('language', '语言', Object.entries(languages), sample?.language) +
    textField('transcript', '逐字稿', sample?.transcript);
}

function recordWav(buffer) {
  const frames = buffer.length;
  const bytes = new ArrayBuffer(44 + frames * 2);
  const out = new DataView(bytes);
  const tag = (offset, value) => Array.from(value).forEach((char, index) => out.setUint8(offset + index, char.charCodeAt(0)));
  const word = (offset, value) => out.setUint16(offset, value, true);
  const size = (offset, value) => out.setUint32(offset, value, true);
  tag(0, 'RIFF'); size(4, 36 + frames * 2); tag(8, 'WAVE'); tag(12, 'fmt ');
  size(16, 16); word(20, 1); word(22, 1); size(24, buffer.sampleRate);
  size(28, buffer.sampleRate * 2); word(32, 2); word(34, 16); tag(36, 'data'); size(40, frames * 2);
  const channel = buffer.getChannelData(0);
  for (let index = 0; index < frames; index += 1) {
    const sample = Math.max(-1, Math.min(1, channel[index]));
    out.setInt16(44 + index * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new Blob([bytes], {type: 'audio/wav'});
}

function recordSample() {
  let recorder;
  let stream;
  let wav;
  let url;
  let limit;
  let active = true;
  const stopTracks = () => stream?.getTracks().forEach(track => track.stop());
  showDialog('录制样本', sampleFields() + '<div><button type="button" id="start-record">开始录制</button>' +
    '<p class="muted" id="record-status" aria-live="polite"></p><audio id="record-audio" controls hidden></audio></div>', data => {
    if (!wav) throw new Error('请先录制一段音频。');
    data.set('file', wav, 'recording.wav');
    data.set('source', 'recorded');
    return api('samples', 'POST', data);
  }, '保存', () => {
    active = false;
    clearTimeout(limit);
    if (recorder?.state === 'recording') recorder.stop();
    stopTracks();
    if (url) URL.revokeObjectURL(url);
  });
  const trigger = fields.querySelector('#start-record');
  const hint = fields.querySelector('#record-status');
  const player = fields.querySelector('#record-audio');
  save.disabled = true;
  trigger.addEventListener('click', async () => {
    if (recorder?.state === 'recording') {
      trigger.disabled = true;
      recorder.stop();
      return;
    }
    trigger.disabled = true;
    save.disabled = true;
    try {
      if (!navigator.mediaDevices || !window.MediaRecorder) throw new Error('请用本机管理地址打开页面，并允许麦克风访问。');
      stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1}});
      if (!active) {
        stopTracks();
        return;
      }
      const chunks = [];
      recorder = new MediaRecorder(stream);
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onstop = async () => {
        clearTimeout(limit);
        stopTracks();
        if (!active) return;
        let context;
        try {
          context = new AudioContext({sampleRate: 24000});
          const buffer = await context.decodeAudioData(await new Blob(chunks, {type: recorder.mimeType}).arrayBuffer());
          if (!active) return;
          if (buffer.duration < 0.25) throw new Error('请录制至少 0.25 秒。');
          wav = recordWav(buffer);
          if (url) URL.revokeObjectURL(url);
          url = URL.createObjectURL(wav);
          player.src = url;
          player.hidden = false;
          hint.textContent = '录制完成';
        } catch (error) {
          hint.textContent = error.message;
        } finally {
          if (context) await context.close().catch(() => {});
          if (active) {
            trigger.disabled = false;
            trigger.textContent = '重新录制';
            save.disabled = !wav;
          }
        }
      };
      recorder.start();
      limit = setTimeout(() => { if (recorder.state === 'recording') recorder.stop(); }, 119000);
      trigger.disabled = false;
      trigger.textContent = '结束录制';
      hint.textContent = '正在录制…';
    } catch (error) {
      stopTracks();
      hint.textContent = error.message;
      trigger.disabled = false;
      save.disabled = !wav;
    }
  });
}

function startPreview(mode, id) {
  previewInitial = mode === 'published' ? {mode, voiceId: id} : {mode, runtimeId: id};
  if (page() === 'preview') draw();
  else location.hash = 'preview';
}

const handlers = {
  tab: id => { tab = id; draw(); },
  download: id => downloadModel(find('models', id)),
  'add-runtime': id => editRuntime(find('models', id)),
  'edit-runtime': id => { const runtime = find('runtimes', id); editRuntime(modelFor(runtime), runtime); },
  'add-recipe': () => editRecipe(),
  'edit-recipe': id => editRecipe(find('recipes', id)),
  'use-sample': id => editRecipe(undefined, id),
  'add-voice': () => editVoice(),
  'edit-voice': id => editVoice(find('voices', id)),
  'test-voice': id => startPreview('published', id),
  'test-runtime': id => startPreview('runtime', id),
  upload: () => showDialog('上传 WAV', sampleFields() +
    '<label>音频文件<input name="file" type="file" accept=".wav,audio/wav" required></label>',
  data => api('samples', 'POST', data), '上传'),
  'edit-sample': id => showDialog('编辑样本', sampleFields(find('samples', id)),
    data => api('samples/' + id, 'PUT', Object.fromEntries(data))),
  record: recordSample,
  'copy-voice': async id => { await navigator.clipboard.writeText(id); notice('已复制语音 ID。'); },
  'copy-url': async value => { await navigator.clipboard.writeText(value); notice('已复制地址。'); },
};

section.addEventListener('click', async event => {
  const trigger = event.target.closest('button[data-action]');
  if (!trigger) return;
  const {action, id} = trigger.dataset;
  try {
    if (action.startsWith('delete-')) {
      const table = action.slice(7) + 's';
      const resource = find(table, id);
      if (window.confirm('删除' + names[table] + '「' + resource.name + '」？')) {
        await api(table + '/' + id, 'DELETE');
        if (previewResult?.sample.id === id) previewResult = null;
        await refresh();
        notice('已删除。');
      }
    } else {
      await handlers[action]?.(id);
    }
  } catch (error) {
    notice(error.message, true);
  }
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (save.disabled) return;
  save.disabled = true;
  errorBox.hidden = true;
  try {
    await onSave(new FormData(form));
    dialog.close();
    await refresh(page() !== 'preview');
    notice('已保存。');
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    save.disabled = false;
  }
});

dialog.addEventListener('close', () => { onClose?.(); onClose = null; });
document.querySelector('#close-dialog').addEventListener('click', () => dialog.close());
document.querySelector('#cancel').addEventListener('click', () => dialog.close());
window.addEventListener('hashchange', draw);

async function connect() {
  try {
    await refresh();
  } catch (error) {
    status.textContent = '连接失败';
    document.querySelector('#status-dot').classList.remove('online');
    section.innerHTML = title(titles[page()]) + empty('连接失败，正在重试。');
    setTimeout(connect, 3000);
  }
}
connect();
setInterval(() => {
  if (page() === 'models' && Object.values(state?.downloads || {}).some(item => ['queued', 'running'].includes(item.status))) {
    refresh().catch(error => notice(error.message, true));
  }
}, 2500);
