'use strict';

const main = document.querySelector('#page');
const dialog = document.querySelector('#dialog');
const form = document.querySelector('#form');
const fields = document.querySelector('#fields');
const saveButton = document.querySelector('#save');
const cancelButton = document.querySelector('#cancel');
const errorBox = document.querySelector('#form-error');

const PAGES = {voices: '语音', studio: '试听与生成', samples: '样本库', models: '模型', status: '状态'};
const PARAM_LABELS = {language: '语言', speaker: '内置音色', instructions: '声音描述', sample_id: '参考音', speaker_only: '仅使用音色'};
const SOURCES = {generated: '生成', recorded: '录制', uploaded: '上传'};
const MODEL_STATES = {downloaded: '已下载', specified: '指定文件', downloading: '下载中', failed: '下载失败', missing: '文件失效', absent: '未就绪'};
const BACKEND_STATES = {ready: '可用', checking: '检测中', unavailable: '不可用'};
const READY = ['downloaded', 'specified'];
const REDRAW_WHILE_BUSY = ['voices', 'models', 'status'];

let state;
let onSave = null;
let onClose = null;
let noticeTimer;
const view = {studioVoice: '', studioText: '', generating: false, studioError: '', autoplay: '',
  filter: {source: '', voice: '', model: ''}};

// Formatting

const page = () => Object.hasOwn(PAGES, location.hash.slice(1)) ? location.hash.slice(1) : 'voices';
const esc = value => String(value ?? '').replace(/[&<>"']/g, letter =>
  ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[letter]);
const find = (list, id) => list.find(item => item.id === id);
const modelOf = id => find(state.models, id);
const isReady = model => Boolean(model) && READY.includes(model.status.state);
const sampleURL = id => '/admin/api/samples/' + encodeURIComponent(id) + '/audio';
const generationURL = id => '/admin/api/generations/' + encodeURIComponent(id) + '/audio';
const empty = value => value === undefined || value === null || value === '' || value === false;
const dirname = path => path.replace(/[\\/][^\\/]*$/, '');

function size(bytes) {
  const mb = bytes / 1048576;
  if (mb >= 1024) return (mb / 1024).toFixed(1) + ' GB';
  return (mb >= 10 ? Math.round(mb) : mb.toFixed(1)) + ' MB';
}

function seconds(value) {
  if (value < 60) return value.toFixed(1) + ' 秒';
  return Math.floor(value / 60) + ' 分 ' + String(Math.round(value % 60)).padStart(2, '0') + ' 秒';
}

function time(iso) {
  const date = new Date(iso);
  const pad = number => String(number).padStart(2, '0');
  return (date.getMonth() + 1) + ' 月 ' + date.getDate() + ' 日 ' + pad(date.getHours()) + ':' + pad(date.getMinutes());
}

// Building blocks

async function api(path, method = 'GET', body) {
  const options = {method};
  if (body instanceof FormData) {
    options.body = body;
  } else if (body !== undefined) {
    options.headers = {'Content-Type': 'application/json'};
    options.body = JSON.stringify(body);
  }
  const result = await fetch('/admin/api/' + path, options);
  if (!result.ok) {
    const payload = await result.json().catch(() => ({}));
    throw new Error(payload.error?.message || '请求失败，请重试。');
  }
  if (result.status === 204) return undefined;
  return (result.headers.get('content-type') || '').includes('json') ? result.json() : result.text();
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
  return '<button type="button" data-action="' + action + '" data-id="' + esc(id) + '" class="' + classes + '"' +
    (disabled ? ' disabled' : '') + '>' + label + '</button>';
}

const link = (label, target) => '<button type="button" class="link" data-nav="' + target + '">' + label + '</button>';
const badge = (text, tone = '') => '<span class="badge ' + tone + '">' + esc(text) + '</span>';
const help = text => '<span class="help" tabindex="0" title="' + esc(text) + '" aria-label="' + esc(text) + '">?</span>';
const panel = content => '<div class="panel">' + content + '</div>';
const emptyPanel = content => panel('<div class="empty">' + content + '</div>');

function header(heading, actions = '', lead = '') {
  return '<header class="page-header"><div><h1>' + heading + '</h1>' + (lead ? '<p class="lead">' + lead + '</p>' : '') +
    '</div>' + (actions ? '<div class="actions">' + actions + '</div>' : '') + '</header>';
}

function section(heading, content, actions = '') {
  return '<section class="block"><div class="section-head"><h2>' + heading + '</h2>' +
    (actions ? '<div class="actions">' + actions + '</div>' : '') + '</div>' + content + '</section>';
}

function row(title, summary, actions, details = '') {
  return '<article class="row"><div class="row-main"><h3>' + title + '</h3>' +
    (summary ? '<p class="muted">' + summary + '</p>' : '') + details + '</div>' +
    (actions ? '<div class="actions">' + actions + '</div>' : '') + '</article>';
}

function select(name, label, options, value, extra = '') {
  const choices = options.length ? options : [{value: '', label: '暂无可选项', disabled: true}];
  return '<label class="field"><span class="label">' + label + '</span><select name="' + name + '"' + extra + '>' +
    choices.map(option => '<option value="' + esc(option.value) + '"' + (option.value === value ? ' selected' : '') +
      (option.disabled ? ' disabled' : '') + '>' + esc(option.label) + '</option>').join('') + '</select></label>';
}

function input(name, label, value = '', extra = '') {
  return '<label class="field"><span class="label">' + label + '</span><input name="' + name + '" value="' +
    esc(value) + '"' + extra + '></label>';
}

function textarea(name, label, value = '', extra = '') {
  return '<label class="field"><span class="label">' + label + '</span><textarea name="' + name + '"' + extra + '>' +
    esc(value) + '</textarea></label>';
}

// Shared descriptions

function backendLabel(id) {
  const backend = state.backends[id];
  return (backend?.label ?? id) + (backend?.state === 'ready' ? '' : '（' + BACKEND_STATES[backend?.state ?? 'checking'] + '）');
}

function paramText(model, key, value) {
  const param = model?.params.find(item => item.key === key);
  if (!param || empty(value)) return '';
  if (param.kind === 'choice') return param.options.find(option => option.value === value)?.label ?? value;
  if (param.kind === 'speaker') return model.speakers.find(speaker => speaker.value === value)?.label ?? value;
  if (param.kind === 'sample') return '参考音「' + (find(state.samples, value)?.name ?? '已删除') + '」';
  if (param.kind === 'flag') return param.label;
  return '“' + (value.length > 28 ? value.slice(0, 28) + '…' : value) + '”';
}

function voiceSummary(voice) {
  const model = modelOf(voice.model_id);
  const params = (model?.params ?? []).map(param => paramText(model, param.key, voice.params[param.key]));
  return [model?.name ?? voice.model_id, ...params].filter(Boolean).join(' · ');
}

function capabilities(model) {
  const kinds = model.params.map(param => ({sample: '参考音克隆', speaker: '内置音色'})[param.kind] ??
    (param.kind === 'text' ? (param.required ? '声音描述' : '可选声音描述') : '')).filter(Boolean);
  const language = model.params.find(param => param.key === 'language');
  const languages = language ? (language.options.length > 3 ? language.options.length + ' 种语言' :
    language.options.map(option => option.label).join('、')) : '';
  return [...kinds, languages].filter(Boolean).join(' · ');
}

// Voices

function voicesPage() {
  const ready = state.models.filter(isReady);
  let content;
  if (state.voices.length) {
    content = panel(state.voices.map(voice => row(
      esc(voice.name) + (voice.problem ? ' ' + badge('不可用：' + voice.problem, 'bad') : ''),
      esc(voiceSummary(voice)),
      button('试听', 'voice-try', voice.id, '', Boolean(voice.problem)) + button('复制 ID', 'copy-text', voice.id) +
        button('编辑', 'voice-edit', voice.id) + button('复制', 'voice-copy', voice.id) +
        button('删除', 'voice-delete', voice.id, 'danger'),
    )).join(''));
  } else if (ready.length) {
    content = emptyPanel('<p>新建一条语音：选好模型和运行环境，调好声音参数，就能试听和生成样本，客户端也能用它的 ID 调用。</p>');
  } else {
    content = emptyPanel('<p>还没有可用的模型。先到「模型」下载模型，或使用已有的本地模型文件。</p><p>' +
      link('前往「模型」', 'models') + '</p>');
  }
  main.innerHTML = header('语音', button('新建语音', 'voice-new', '', 'primary', !ready.length)) + content;
}

function accepts(model, param, value, params) {
  if (param.kind === 'choice') return param.options.some(option => option.value === value);
  if (param.kind === 'speaker') {
    return model.speakers.some(speaker => speaker.value === value && (!speaker.language || speaker.language === params.language));
  }
  if (param.kind === 'sample') return Boolean(find(state.samples, value));
  if (param.kind === 'text') return typeof value === 'string';
  return value === true;
}

// Keep the values the new model still accepts; report the ones it does not.
function carry(params, model) {
  const kept = {};
  const dropped = [];
  for (const [key, value] of Object.entries(params)) {
    if (empty(value)) continue;
    const param = model.params.find(item => item.key === key);
    if (param && accepts(model, param, value, params)) kept[key] = value;
    else dropped.push(PARAM_LABELS[key] ?? key);
  }
  return {kept, dropped};
}

function voiceForm(voice = null, preset = {}, after = null) {
  const editing = Boolean(voice);
  const base = voice ?? preset;
  let modelId = base.model_id ?? state.models.find(isReady)?.id;
  if (!modelOf(modelId)) {
    notice('先在「模型」准备一个模型。', true);
    return;
  }
  const values = {runtime: {...(base.runtime ?? {})}, params: carry(base.params ?? {}, modelOf(modelId)).kept};
  const options = state.models.map(model => ({value: model.id, label: model.name + (isReady(model) ? '' : '（未就绪）'),
    disabled: !isReady(model) && model.id !== modelId}));
  showDialog(editing ? '编辑语音' : '新建语音',
    '<fieldset><legend>基本信息</legend>' +
      input('name', '名称', voice?.name ?? preset.name ?? '', ' required maxlength="100"') +
      (editing ? '<div class="field"><span class="label">ID</span><div class="inline"><code>' + esc(voice.id) + '</code>' +
        button('复制', 'copy-text', voice.id, 'small') + '</div></div>' : '') + '</fieldset>' +
    '<fieldset><legend>模型与运行环境</legend>' + select('model_id', '模型', options, modelId) +
      '<p class="hint">未就绪的模型需要先在' + link('「模型」', 'models') + '准备。</p>' +
      '<div class="fields two" id="voice-runtime"></div></fieldset>' +
    '<fieldset><legend>声音参数</legend><p class="hint warn" id="voice-dropped" hidden></p>' +
      '<div class="fields" id="voice-params"></div></fieldset>',
    async () => {
      const body = {name: form.elements.name.value, model_id: modelId, runtime: values.runtime, params: readParams()};
      const saved = await api(editing ? 'voices/' + voice.id : 'voices', editing ? 'PUT' : 'POST', body);
      after?.(saved);
      return editing ? '已保存。' : '已创建语音。';
    }, editing ? '保存' : '创建', null, true);

  const runtimeBox = fields.querySelector('#voice-runtime');
  const paramsBox = fields.querySelector('#voice-params');
  const droppedNote = fields.querySelector('#voice-dropped');

  function renderRuntime() {
    const model = modelOf(modelId);
    if (!model.backends.includes(values.runtime.backend)) values.runtime = {backend: model.backends[0]};
    const backendId = values.runtime.backend;
    const backend = state.backends[backendId];
    const devices = backend?.state === 'ready' ? backend.devices : [];
    const choices = devices.map(device => ({value: device.id, label: device.name}));
    if (values.runtime.device && !devices.some(device => device.id === values.runtime.device)) {
      choices.push({value: values.runtime.device, label: values.runtime.device + '（未检测到）'});
    }
    if (!values.runtime.device) {
      values.runtime.device = (devices.find(device => device.id === 'cpu' && backendId === 'pytorch') ?? devices[0])?.id ?? '';
    }
    const waiting = backend?.state === 'checking' ? '正在检测运行环境…' :
      backend?.state === 'unavailable' ? backend.label + ' 不可用：' + backend.message + '安装方法见 README。' : '';
    runtimeBox.innerHTML = select('backend', '后端', model.backends.map(id => ({value: id, label: backendLabel(id)})), backendId) +
      select('device', '设备', choices.length ? choices : [{value: '', label: '没有可用的设备', disabled: true}],
        values.runtime.device, ' required') + (waiting ? '<p class="hint span">' + esc(waiting) + '</p>' : '');
    runtimeBox.querySelector('[name=backend]').addEventListener('change', event => {
      values.runtime = {backend: event.target.value};
      renderRuntime();
    });
    runtimeBox.querySelector('[name=device]').addEventListener('change', event => { values.runtime.device = event.target.value; });
  }

  function readParams() {
    const model = modelOf(modelId);
    const result = {};
    for (const param of model.params) {
      const element = form.elements[param.key];
      if (!element) continue;
      result[param.key] = param.kind === 'flag' ? element.checked : element.value;
    }
    return result;
  }

  function paramField(model, param) {
    const value = values.params[param.key];
    const label = param.label + (param.help ? ' ' + help(param.help) : '');
    if (param.kind === 'choice') {
      return select(param.key, label, param.options, value ?? param.options[0]?.value, ' required');
    }
    if (param.kind === 'speaker') {
      const language = values.params.language ?? model.params.find(item => item.key === 'language')?.options[0]?.value;
      const speakers = model.speakers.filter(speaker => !speaker.language || speaker.language === language);
      const chosen = speakers.some(speaker => speaker.value === value) ? value : speakers[0]?.value;
      return select(param.key, label, speakers.length ? speakers : [{value: '', label: '这个语言没有可用的音色', disabled: true}],
        chosen, ' required');
    }
    if (param.kind === 'text') {
      return textarea(param.key, label + (param.required ? '' : '（可选）'), value ?? '',
        ' maxlength="4096" rows="3" placeholder="' + esc(param.placeholder) + '"' + (param.required ? ' required' : ''));
    }
    if (param.kind === 'flag') {
      return '<label class="check"><input type="checkbox" name="' + param.key + '"' + (value ? ' checked' : '') + '> ' + label + '</label>';
    }
    const guide = '到' + link('「试听与生成」', 'studio') + '用已有语音生成，或到' + link('「样本库」', 'samples') + '录制、上传。';
    if (!state.samples.length) {
      return '<div class="field"><span class="label">' + label + '</span><div class="callout">样本库还没有样本。' + guide + '</div></div>';
    }
    const choices = [{value: '', label: '选择样本…', disabled: true}].concat(state.samples.map(sample =>
      ({value: sample.id, label: sample.name + ' · ' + seconds(sample.duration) + ' · ' + SOURCES[sample.source]})));
    return select(param.key, label, choices, value ?? '', ' required') + '<div class="sample-preview" id="voice-sample"></div>' +
      '<p class="hint">没有合适的参考音？' + guide + '</p>';
  }

  function previewSample() {
    const target = fields.querySelector('#voice-sample');
    const sample = find(state.samples, form.elements.sample_id?.value);
    if (!target) return;
    target.innerHTML = sample ? '<audio controls preload="none" src="' + sampleURL(sample.id) + '"></audio>' +
      (sample.transcript ? '<p class="quote">' + esc(sample.transcript) + '</p>' :
        '<p class="hint warn">这份样本还没有逐字稿。补写逐字稿，或选择「仅使用音色」。</p>') : '';
  }

  function renderParams() {
    const model = modelOf(modelId);
    paramsBox.innerHTML = model.params.map(param => paramField(model, param)).join('');
    form.elements.language?.addEventListener('change', () => {
      values.params = readParams();
      renderParams();
    });
    form.elements.sample_id?.addEventListener('change', previewSample);
    previewSample();
  }

  form.elements.model_id.addEventListener('change', event => {
    const {kept, dropped} = carry(readParams(), modelOf(event.target.value));
    modelId = event.target.value;
    values.params = kept;
    droppedNote.textContent = dropped.length ? '以下设置不适用于新模型，已清空：' + dropped.join('、') + '。' : '';
    droppedNote.hidden = !dropped.length;
    renderRuntime();
    renderParams();
  });
  renderRuntime();
  renderParams();
}

// Studio

function generationCard(item) {
  const facts = [item.model_name, seconds(item.duration), 'RTF ' + (item.rtf ?? 0).toFixed(2), '种子 ' + item.seed, time(item.created_at)];
  return '<article class="panel result"><div class="result-head"><div><h3>' + esc(item.voice_name) + '</h3><p class="muted">' +
    esc(facts.join(' · ')) + '</p></div><div class="actions">' + button('保存为样本', 'generation-save', item.id, 'primary') +
    button('丢弃', 'generation-discard', item.id) + '</div></div><p class="quote">' + esc(item.text) + '</p>' +
    '<audio controls preload="metadata" data-id="' + esc(item.id) + '" src="' + generationURL(item.id) + '"></audio></article>';
}

function studioPage() {
  const lead = '用已有语音朗读文字。满意的结果保存到样本库，可以用作克隆语音的参考音。';
  if (!state.voices.length) {
    main.innerHTML = header('试听与生成', '', lead) + emptyPanel('<p>先在' + link('「语音」', 'voices') + '新建一条语音，再回来生成。</p>');
    return;
  }
  if (!find(state.voices, view.studioVoice)) view.studioVoice = (state.voices.find(voice => !voice.problem) ?? state.voices[0]).id;
  const voice = find(state.voices, view.studioVoice);
  const options = state.voices.map(item => ({value: item.id, label: item.name + (item.problem ? '（' + item.problem + '）' : '')}));
  const cold = !voice.problem && state.loaded[voice.runtime.device] !== voice.model_id;
  main.innerHTML = header('试听与生成', '', lead) +
    '<div class="studio"><form class="panel panel-pad stack" id="studio-form">' +
      '<div class="inline-field">' + select('voice', '语音', options, view.studioVoice) + button('编辑语音', 'voice-edit', voice.id) + '</div>' +
      '<p class="hint">' + esc(voiceSummary(voice)) + '</p>' +
      (voice.problem ? '<p class="hint bad">这条语音暂时不可用：' + esc(voice.problem) + '。</p>' : '') +
      textarea('input', '朗读文本', view.studioText, ' required maxlength="4096" rows="5"') +
      '<div class="actions"><button type="submit" class="primary"' + (view.generating || voice.problem ? ' disabled' : '') + '>' +
        (view.generating ? '正在生成…' : '生成') + '</button>' +
        (cold ? '<span class="hint">首次使用需要先加载模型，会多花一些时间。</span>' : '') + '</div>' +
      '<p class="error" role="alert"' + (view.studioError ? '' : ' hidden') + '>' + esc(view.studioError) + '</p></form>' +
    section('生成结果', state.generations.length ? '<div class="stack">' + state.generations.map(generationCard).join('') + '</div>' :
      emptyPanel('<p>生成的结果会列在这里。保存之前它们只是临时的，服务重启后清除。</p>')) + '</div>';
  const editor = main.querySelector('#studio-form');
  editor.elements.voice.addEventListener('change', event => {
    view.studioVoice = event.target.value;
    view.studioText = editor.elements.input.value;
    draw();
  });
  editor.elements.input.addEventListener('input', event => { view.studioText = event.target.value; });
  editor.addEventListener('submit', event => {
    event.preventDefault();
    generate();
  });
  if (view.autoplay) {
    main.querySelector('audio[data-id="' + view.autoplay + '"]')?.play().catch(() => {});
    view.autoplay = '';
  }
}

async function generate() {
  if (view.generating || !view.studioText.trim()) return;
  view.generating = true;
  view.studioError = '';
  draw();
  try {
    const result = await api('generations', 'POST', {voice_id: view.studioVoice, input: view.studioText});
    view.autoplay = result.id;
    await refresh(false);
  } catch (error) {
    view.studioError = error.message;
  } finally {
    view.generating = false;
    if (page() === 'studio') draw();
  }
}

function saveGeneration(item) {
  showDialog('保存为样本', input('name', '样本名称', item.voice_name + ' ' + time(item.created_at), ' required maxlength="100"') +
    textarea('transcript', '逐字稿', item.text, ' maxlength="4096" rows="3"') + noteField(), async data => {
    await api('generations/' + item.id + '/save', 'POST',
      {name: data.get('name'), transcript: data.get('transcript'), note: data.get('note')});
    await api('generations/' + item.id, 'DELETE');
    return '已保存到样本库。';
  }, '保存');
}

// Samples

const noteField = (value = '') => textarea('note', '备注（可选）', value,
  ' maxlength="4096" rows="2" placeholder="例如语言、录制条件或用途"');

function sampleFields(sample) {
  return input('name', '样本名称', sample?.name ?? '', ' required maxlength="100"') +
    textarea('transcript', '逐字稿', sample?.transcript ?? '', ' maxlength="4096" rows="3"') + noteField(sample?.note);
}

function sampleRow(sample) {
  const origin = sample.origin;
  const facts = [SOURCES[sample.source], seconds(sample.duration), sample.sample_rate / 1000 + ' kHz', time(sample.created_at)];
  const made = origin ? [origin.voice_name ? '由「' + origin.voice_name + '」生成' : '生成', origin.model_name,
    origin.runtime && (state.backends[origin.runtime.backend]?.label ?? origin.runtime.backend), origin.runtime?.device,
    origin.seed !== undefined && origin.seed !== null ? '种子 ' + origin.seed : ''].filter(Boolean) : [];
  const from = (made.length ? '<p class="muted">' + esc(made.join(' · ')) + '</p>' : '') + (origin?.summary?.length ?
    '<p class="muted">' + esc(origin.summary.map(([label, value]) => label + '：' + value).join('；')) + '</p>' : '');
  const transcript = sample.transcript ? '<details><summary>逐字稿</summary><p>' + esc(sample.transcript) + '</p></details>' :
    '<p class="hint">还没有逐字稿</p>';
  const clone = state.models.some(model => model.params.some(param => param.kind === 'sample'));
  return row(esc(sample.name), esc(facts.join(' · ')),
    (clone ? button('用它创建克隆语音', 'sample-clone', sample.id) : '') + button('编辑', 'sample-edit', sample.id) +
      button('删除', 'sample-delete', sample.id, 'danger'),
    from + (sample.note ? '<p class="note">' + esc(sample.note) + '</p>' : '') +
      '<audio controls preload="none" src="' + sampleURL(sample.id) + '"></audio>' + transcript);
}

function samplesPage() {
  const filter = view.filter;
  const voices = new Map();
  const models = new Map();
  for (const sample of state.samples) {
    if (sample.origin?.voice_id) voices.set(sample.origin.voice_id, sample.origin.voice_name);
    if (sample.origin?.model_id) models.set(sample.origin.model_id, sample.origin.model_name);
  }
  const all = [{value: '', label: '全部'}];
  const list = state.samples.filter(sample => (!filter.source || sample.source === filter.source) &&
    (!filter.voice || sample.origin?.voice_id === filter.voice) && (!filter.model || sample.origin?.model_id === filter.model));
  const filters = '<div class="filters">' +
    select('source', '来源', all.concat(Object.entries(SOURCES).map(([value, label]) => ({value, label}))), filter.source) +
    (voices.size ? select('voice', '生成语音', all.concat([...voices].map(([value, label]) => ({value, label}))), filter.voice) : '') +
    (models.size ? select('model', '生成模型', all.concat([...models].map(([value, label]) => ({value, label}))), filter.model) : '') +
    '</div>';
  const actions = button('录制样本', 'sample-record') + button('上传样本', 'sample-upload', '', 'primary');
  main.innerHTML = header('样本库', actions) + (state.samples.length ?
    filters + (list.length ? panel(list.map(sampleRow).join('')) : emptyPanel('<p>没有符合条件的样本。</p>')) :
    emptyPanel('<p>保存的生成结果、录制和上传的音频都放在这里。</p><p>可以到' + link('「试听与生成」', 'studio') +
      '用已有语音生成，也可以直接录制或上传。</p>'));
  main.querySelectorAll('.filters select').forEach(element => element.addEventListener('change', () => {
    filter[element.name] = element.value;
    draw();
  }));
}

function cloneFromSample(sample) {
  const model = state.models.find(item => isReady(item) && item.params.some(param => param.kind === 'sample'));
  if (!model) {
    notice('先在「模型」准备一个支持参考音克隆的模型，例如 Qwen3-TTS Base。', true);
    return;
  }
  const params = {sample_id: sample.id};
  if (sample.origin?.params?.language) params.language = sample.origin.params.language;
  voiceForm(null, {model_id: model.id, name: sample.name, params}, () => { location.hash = 'voices'; });
}

function recordWav(buffer) {
  const frames = buffer.length;
  const bytes = new ArrayBuffer(44 + frames * 2);
  const out = new DataView(bytes);
  const tag = (offset, value) => Array.from(value).forEach((char, index) => out.setUint8(offset + index, char.charCodeAt(0)));
  const word = (offset, value) => out.setUint16(offset, value, true);
  const long = (offset, value) => out.setUint32(offset, value, true);
  tag(0, 'RIFF'); long(4, 36 + frames * 2); tag(8, 'WAVE'); tag(12, 'fmt ');
  long(16, 16); word(20, 1); word(22, 1); long(24, buffer.sampleRate);
  long(28, buffer.sampleRate * 2); word(32, 2); word(34, 16); tag(36, 'data'); long(40, frames * 2);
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
  showDialog('录制样本', sampleFields() + '<div class="recorder"><button type="button" id="start-record">开始录制</button>' +
    '<p class="hint" id="record-status" aria-live="polite"></p><audio id="record-audio" controls hidden></audio></div>', data => {
    if (!wav) throw new Error('请先录制一段音频。');
    data.set('file', wav, 'recording.wav');
    data.set('source', 'recorded');
    return api('samples', 'POST', data).then(() => '已保存到样本库。');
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
  saveButton.disabled = true;
  trigger.addEventListener('click', async () => {
    if (recorder?.state === 'recording') {
      trigger.disabled = true;
      recorder.stop();
      return;
    }
    trigger.disabled = true;
    saveButton.disabled = true;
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
            saveButton.disabled = !wav;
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
      saveButton.disabled = !wav;
    }
  });
}

// Models

function backendChip(id) {
  const backend = state.backends[id];
  const tone = {ready: 'ok', unavailable: 'bad'}[backend?.state] ?? '';
  return '<span class="chip ' + tone + '">' + esc(backend?.label ?? id) + ' ' + BACKEND_STATES[backend?.state ?? 'checking'] + '</span>';
}

function modelRow(model) {
  const status = model.status;
  const users = state.voices.filter(voice => voice.model_id === model.id).length;
  const tone = READY.includes(status.state) ? 'ok' : ['failed', 'missing'].includes(status.state) ? 'bad' :
    status.state === 'downloading' ? 'warn' : 'neutral';
  const facts = [size(model.size), capabilities(model), users ? users + ' 条语音在用' : ''].filter(Boolean).join(' · ');
  let details = '<p class="chips">' + model.backends.map(backendChip).join('') + '</p>';
  let actions;
  if (status.state === 'downloading') {
    const percent = Math.round(status.progress * 100);
    details += '<div class="progress" role="progressbar" aria-valuenow="' + percent + '" aria-valuemin="0" aria-valuemax="100">' +
      '<span style="width:' + percent + '%"></span></div><p class="hint">已完成 ' + percent + '%</p>';
    actions = button('取消下载', 'model-cancel', model.id);
  } else if (status.state === 'downloaded') {
    actions = button('删除', 'model-delete', model.id, 'danger');
  } else if (status.state === 'specified') {
    details += '<p class="path">' + esc(dirname(Object.values(status.paths)[0])) + '</p>';
    actions = button('查看', 'model-view', model.id) + button('修改路径', 'model-locate', model.id) +
      button('移除路径', 'model-unlink', model.id, 'danger');
  } else if (status.state === 'missing') {
    details += '<p class="error">找不到：' + esc(status.missing.join('、')) + '</p>';
    actions = button('修改路径', 'model-locate', model.id) + button('移除路径', 'model-unlink', model.id, 'danger');
  } else {
    if (status.state === 'failed') details += '<details class="error"><summary>查看原因</summary><p>' + esc(status.message) + '</p></details>';
    actions = button((status.state === 'failed' ? '重新下载' : '下载') + '（' + size(model.size) + '）', 'model-download', model.id, 'primary') +
      button('指定文件', 'model-locate', model.id);
  }
  return row(esc(model.variant) + ' ' + badge(MODEL_STATES[status.state], tone), esc(facts), actions, details);
}

function modelsPage() {
  const families = [];
  for (const model of state.models) {
    let family = families.find(item => item.id === model.family);
    if (!family) families.push(family = {id: model.family, name: model.family_name, models: []});
    family.models.push(model);
  }
  main.innerHTML = header('模型', '<span class="hint">已有本地模型文件时，可以批量识别并使用</span>' +
    button('批量识别本地目录', 'model-scan')) +
    '<div class="stack">' + families.map(family => '<section class="panel family"><h2>' + esc(family.name) + '</h2>' +
      family.models.map(modelRow).join('') + '</section>').join('') + '</div>';
}

function locateModel(model) {
  const current = model.status.paths ? dirname(Object.values(model.status.paths)[0]) : '';
  showDialog('指定文件', '<p class="hint">' + esc(model.name) + '。填写模型文件所在的目录，或其中一个文件的完整路径。' +
    '程序按文件自带的信息确认它们属于这个模型。</p>' +
    input('path', '路径', current, ' required placeholder="例如 D:\\TTS\\Models\\Qwen3-TTS"') +
    '<p class="hint">需要的文件：' + esc(model.files.map(file => file.path).join('、')) + '</p>', async data => {
    await api('models/' + model.id + '/location', 'PUT', {path: data.get('path')});
    return '「' + model.name + '」已就绪。';
  }, '使用这些文件');
}

function viewModel(model) {
  const labels = {talker: '模型权重', codec: '12Hz tokenizer', weights: '模型权重', config: '配置文件', voices: '音色目录'};
  showDialog(model.name, '<dl class="paths">' + Object.entries(model.status.paths).map(([role, path]) =>
    '<dt>' + esc(labels[role] ?? role) + '</dt><dd><code>' + esc(path) + '</code></dd>').join('') + '</dl>', null, '关闭');
}

function scanDialog() {
  let found = null;
  let scanned = '';
  showDialog('批量识别本地目录', '<p class="hint">用于批量识别并使用已有的本地模型文件。程序查看这个目录及其下三层子目录，' +
    '按文件自带的信息认出它们属于哪些模型。</p>' + input('path', '目录', '', ' required placeholder="例如 D:\\TTS\\Models"') +
    '<div id="scan-results"></div>', async data => {
    const path = data.get('path').trim();
    if (found === null || path !== scanned) {
      saveButton.textContent = '正在识别…';
      try {
        found = (await api('scan', 'POST', {path})).models;
      } finally {
        saveButton.textContent = '识别';
      }
      scanned = path;
      fields.querySelector('#scan-results').innerHTML = found.length ? '<fieldset><legend>识别到的模型</legend>' +
        found.map(item => '<label class="check"><input type="checkbox" name="scan-model" value="' + esc(item.model_id) + '"' +
          (READY.includes(item.state) ? '' : ' checked') + '> <span>' + esc(item.name) +
          (READY.includes(item.state) ? '（当前：' + MODEL_STATES[item.state] + '）' : '') +
          '<br><span class="path">' + esc(item.directory) + '</span></span></label>').join('') + '</fieldset>' :
        '<p class="hint warn">这个目录里没有找到清单中的模型。</p>';
      saveButton.textContent = found.length ? '使用选中的文件' : '识别';
      return false;
    }
    const ids = [...form.querySelectorAll('[name=scan-model]:checked')].map(element => element.value);
    if (!ids.length) throw new Error('请至少选择一个模型。');
    const {count} = await api('scan/apply', 'POST', {path, model_ids: ids});
    return '已使用 ' + count + ' 个模型的本地文件。';
  }, '识别', null, true);
}

// Status

function statusPage() {
  const info = state.service;
  const endpoints = row('本机 API', esc(info.url + '/v1'), button('复制', 'copy-text', info.url + '/v1')) +
    row('局域网 API', esc(info.lan_url ? info.lan_url + '/v1' : '未开启。启动时加 --lan-host 开启。'),
      info.lan_url ? button('复制', 'copy-text', info.lan_url + '/v1') : '');
  const backends = Object.entries(state.backends).map(([id, backend]) => {
    const tone = {ready: 'ok', unavailable: 'bad'}[backend.state] ?? 'warn';
    const lines = [...(backend.devices ?? []).map(device => '设备：' + device.name), ...(backend.notes ?? []),
      backend.message ? backend.message : ''].filter(Boolean);
    return row(esc(backend.label) + ' ' + badge(BACKEND_STATES[backend.state], tone), esc(backend.version || ''), '',
      lines.map(line => '<p class="muted">' + esc(line) + '</p>').join(''));
  }).join('');
  const loaded = Object.entries(state.loaded);
  const logs = state.logs.map(log => row(esc(log.name), size(log.size), button('查看', 'log-view', log.name))).join('');
  main.innerHTML = header('状态') + '<div class="stack">' +
    section('接口', panel(endpoints)) +
    section('运行环境', panel(backends), button('重新检测', 'detect')) +
    section('已加载的模型', loaded.length ? panel(loaded.map(([device, modelId]) =>
      row(esc(device), esc(modelOf(modelId)?.name ?? modelId), '')).join('')) : emptyPanel('<p>还没有加载模型。第一次生成时按需加载。</p>')) +
    section('最近的错误', state.errors.length ? panel(state.errors.map(error => row(esc(time(error.time)), esc(error.message), '')).join('')) :
      emptyPanel('<p>没有错误。</p>')) +
    section('日志', logs ? panel(logs) : emptyPanel('<p>还没有日志。</p>')) +
    section('数据位置', panel(row('数据目录', esc(info.data_dir), '') + row('模型下载目录', esc(info.models_dir), ''))) + '</div>';
}

// Dialog

function showDialog(heading, html, handler, label = '保存', cleanup = null, wide = false) {
  document.querySelector('#dialog-title').textContent = heading;
  fields.innerHTML = html;
  errorBox.hidden = true;
  saveButton.textContent = label;
  saveButton.disabled = false;
  cancelButton.hidden = !handler;
  dialog.classList.toggle('wide', wide);
  onSave = handler;
  onClose = cleanup;
  dialog.showModal();
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (saveButton.disabled) return;
  if (!onSave) {
    dialog.close();
    return;
  }
  saveButton.disabled = true;
  errorBox.hidden = true;
  try {
    const message = await onSave(new FormData(form));
    if (message === false) return;
    dialog.close();
    await refresh();
    notice(message || '已保存。');
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    saveButton.disabled = false;
  }
});

dialog.addEventListener('close', () => { onClose?.(); onClose = null; });
document.querySelector('#close-dialog').addEventListener('click', () => dialog.close());
cancelButton.addEventListener('click', () => dialog.close());

// Actions

async function remove(path, question, done) {
  if (!window.confirm(question)) return;
  await api(path, 'DELETE');
  await refresh();
  notice(done);
}

const handlers = {
  'copy-text': async value => { await navigator.clipboard.writeText(value); notice('已复制。'); },
  'voice-new': () => voiceForm(),
  'voice-edit': id => voiceForm(find(state.voices, id), {}, saved => { view.studioVoice = saved.id; }),
  'voice-copy': id => {
    const voice = find(state.voices, id);
    voiceForm(null, {...voice, name: voice.name + ' 副本'});
  },
  'voice-try': id => { view.studioVoice = id; location.hash = 'studio'; },
  'voice-delete': id => remove('voices/' + id, '删除语音「' + find(state.voices, id).name + '」？使用这个 ID 的客户端将无法再调用它。', '已删除语音。'),
  'generation-save': id => saveGeneration(find(state.generations, id)),
  'generation-discard': async id => { await api('generations/' + id, 'DELETE'); await refresh(); },
  'sample-record': recordSample,
  'sample-upload': () => showDialog('上传样本', sampleFields() +
    '<label class="field"><span class="label">WAV 文件</span><input name="file" type="file" accept=".wav,audio/wav" required></label>' +
    '<p class="hint">16 位 PCM WAV，8 至 96 kHz，0.25 至 120 秒。</p>',
  data => api('samples', 'POST', data).then(() => '已保存到样本库。'), '上传'),
  'sample-edit': id => showDialog('编辑样本', sampleFields(find(state.samples, id)), data =>
    api('samples/' + id, 'PUT', {name: data.get('name'), transcript: data.get('transcript'), note: data.get('note')})),
  'sample-delete': id => remove('samples/' + id, '删除样本「' + find(state.samples, id).name + '」？', '已删除样本。'),
  'sample-clone': id => cloneFromSample(find(state.samples, id)),
  'model-download': async id => { await api('models/' + id + '/download', 'POST'); await refresh(); notice('已开始下载。'); },
  'model-cancel': async id => { await api('models/' + id + '/download', 'DELETE'); await refresh(); },
  'model-delete': id => {
    const model = modelOf(id);
    const users = state.voices.filter(voice => voice.model_id === id).length;
    return remove('models/' + id + '/files', '删除「' + model.name + '」已下载的文件？' +
      (users ? users + ' 条语音会变为不可用。' : '') + '其他模型仍要用的共享文件会保留。', '已删除模型文件。');
  },
  'model-locate': id => locateModel(modelOf(id)),
  'model-view': id => viewModel(modelOf(id)),
  'model-unlink': id => {
    const model = modelOf(id);
    const users = state.voices.filter(voice => voice.model_id === id).length;
    return remove('models/' + id + '/location', '移除「' + model.name + '」的路径？文件本身不会删除。' +
      (users ? users + ' 条语音会变为不可用。' : ''), '已移除路径。');
  },
  'model-scan': scanDialog,
  detect: async () => { await api('backends/detect', 'POST'); await refresh(); },
  'log-view': async name => showDialog(name, '<pre class="log">' + esc(await api('logs/' + encodeURIComponent(name))) + '</pre>',
    null, '关闭', null, true),
};

document.addEventListener('click', async event => {
  const nav = event.target.closest('[data-nav]');
  if (nav) {
    if (dialog.open) dialog.close();
    location.hash = nav.dataset.nav;
    return;
  }
  const trigger = event.target.closest('button[data-action]');
  if (!trigger) return;
  try {
    await handlers[trigger.dataset.action]?.(trigger.dataset.id);
  } catch (error) {
    notice(error.message, true);
  }
});

// Page lifecycle

function draw() {
  document.querySelectorAll('[data-page]').forEach(item => {
    if (item.dataset.page === page()) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  });
  document.title = PAGES[page()] + ' · TTS Faster Runner';
  if (state) ({voices: voicesPage, studio: studioPage, samples: samplesPage, models: modelsPage, status: statusPage})[page()]();
}

async function refresh(render = true) {
  state = await api('state');
  document.querySelector('#connection').textContent = '服务已连接';
  document.querySelector('#status-dot').classList.add('online');
  if (render) draw();
}

// Draw at once from what is known, then again with fresh state (API clients change it too).
window.addEventListener('hashchange', () => {
  draw();
  refresh().catch(error => notice(error.message, true));
});

async function connect() {
  try {
    await refresh();
  } catch (error) {
    document.querySelector('#connection').textContent = '连接失败';
    document.querySelector('#status-dot').classList.remove('online');
    main.innerHTML = header(PAGES[page()]) + emptyPanel('<p>连接失败，正在重试。</p>');
    setTimeout(connect, 3000);
  }
}
connect();

setInterval(async () => {
  if (!state || document.hidden) return;
  const busy = state.models.some(model => model.status.state === 'downloading') ||
    Object.values(state.backends).some(backend => backend.state === 'checking');
  if (!busy) return;
  try {
    await refresh(false);
    if (!dialog.open && REDRAW_WHILE_BUSY.includes(page())) draw();
  } catch (error) {
    // The next tick retries.
  }
}, 1500);
