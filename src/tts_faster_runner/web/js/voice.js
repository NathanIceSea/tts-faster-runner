// Voice configurations: a model, the runtime environment it runs in and the voice params it takes.
// A saved voice is a named configuration; the studio tunes one before (or without) saving it.
// The editor here is the one form for both.

import {BACKEND_STATES, SOURCES, api, deviceLabel, html, isReady, join, modelOf, sampleOf,
  sampleURL, seconds, state} from './lib.js';
import {checkbox, copyButton, facts, fieldset, help, input, link, notice, openDialog, quote, select,
  textarea} from './ui.js';

const empty = value => value === undefined || value === null || value === '' || value === false;

// A configuration holds exactly what the voices API takes.
export const configOf = voice => ({name: voice.name, model_id: voice.model_id, runtime: {...voice.runtime},
  params: {...voice.params}});

// A configuration for the given model, or the first ready one; null when no model is ready.
export function blankConfig({name = '', model_id = '', params = {}} = {}) {
  const model = modelOf(model_id) ?? state.models.find(isReady);
  return model ? {name, model_id: model.id, runtime: {}, params: {...params}} : null;
}

// Same model, runtime and params (the name aside), comparing values the way the service stores them.
export function sameConfig(one, other) {
  const key = config => {
    const model = modelOf(config.model_id);
    const params = (model?.params ?? []).map(param => {
      const value = config.params[param.key];
      return param.kind === 'flag' ? Boolean(value) : param.kind === 'text' ? String(value ?? '').trim() : value ?? '';
    });
    return JSON.stringify([config.model_id, config.runtime.backend, config.runtime.device, params]);
  };
  return key(one) === key(other);
}

// Descriptions

export function paramText(model, param, value) {
  if (empty(value)) return '';
  if (param.kind === 'choice') return param.options.find(option => option.value === value)?.label ?? value;
  if (param.kind === 'speaker') return model.speakers.find(speaker => speaker.value === value)?.label ?? value;
  if (param.kind === 'sample') return '参考音「' + (sampleOf(value)?.name ?? '已删除') + '」';
  if (param.kind === 'flag') return param.label;
  return '“' + (value.length > 40 ? value.slice(0, 40) + '…' : value) + '”';
}

export const paramsSummary = (model, params) => facts(model.params.map(param => paramText(model, param, params[param.key])));

// Compatibility between two models: keep the values the new model still accepts; the rest go back to defaults.

function accepts(model, param, value, params) {
  if (param.kind === 'choice') return param.options.some(option => option.value === value);
  if (param.kind === 'speaker') {
    return model.speakers.some(speaker => speaker.value === value && (!speaker.language || speaker.language === params.language));
  }
  if (param.kind === 'sample') return Boolean(sampleOf(value));
  if (param.kind === 'text') return typeof value === 'string';
  return value === true;
}

function carry(params, model) {
  const kept = {};
  for (const [key, value] of Object.entries(params)) {
    const param = model.params.find(item => item.key === key);
    if (!empty(value) && param && accepts(model, param, value, params)) kept[key] = value;
  }
  return kept;
}

// Choices

function backendLabel(id) {
  const backend = state.backends[id];
  return (backend?.label ?? id) + (backend?.state === 'ready' ? '' : '（' + BACKEND_STATES[backend?.state ?? 'checking'] + '）');
}

// A language whose libraries are missing stays listed but can only be kept, not newly picked.
function choiceOptions(param, backendId, current) {
  const blocked = param.key === 'language' ? state.backends[backendId]?.unavailable_languages ?? {} : {};
  return param.options.map(option => blocked[option.value] ? {...option, label: option.label + '（需要 ' +
    blocked[option.value] + '）', disabled: option.value !== current} : option);
}

const speakersFor = (model, language) => model.speakers.filter(speaker => !speaker.language || speaker.language === language);

// Every param gets a value the form can show: the current one when still valid, otherwise the first choice.
function resolveParams(model, params, backendId) {
  const result = {};
  const ordered = [...model.params].sort((one, other) => (other.key === 'language') - (one.key === 'language'));
  for (const param of ordered) {
    const value = params[param.key];
    if (param.kind === 'choice') {
      const options = choiceOptions(param, backendId, value);
      result[param.key] = options.some(option => option.value === value) ? value :
        options.find(option => !option.disabled)?.value ?? '';
    } else if (param.kind === 'speaker') {
      const speakers = speakersFor(model, result.language);
      result[param.key] = speakers.some(speaker => speaker.value === value) ? value : speakers[0]?.value ?? '';
    } else if (param.kind === 'text') {
      result[param.key] = typeof value === 'string' ? value : '';
    } else if (param.kind === 'flag') {
      result[param.key] = value === true;
    } else {
      result[param.key] = sampleOf(value) ? value : '';
    }
  }
  return result;
}

// The editor. It replaces what is in container with its own element, so its listener goes when it does,
// and keeps config (mutated in place) equal to what the form shows. Without basics it leaves out the name.

export function voiceEditor(container, config, {voiceId = '', basics = true, onChange = () => {}} = {}) {
  const host = document.createElement('div');
  host.className = 'voice-form';
  container.replaceChildren(host);
  host.innerHTML = String(html`
    ${basics && fieldset('基本信息', html`
      ${input('name', '名称', config.name, {required: true, maxlength: 100, autocomplete: 'off'})}
      ${voiceId && html`<div class="field"><span class="label">ID</span>
        <span class="id-line"><code>${voiceId}</code>${copyButton(voiceId, '复制 ID')}</span></div>`}`)}
    ${fieldset('模型与运行环境', html`
      <div data-part="model"></div>
      <div class="grid-2" data-part="runtime"></div>
      <p class="hint" data-part="runtime-hint" hidden></p>`)}
    ${fieldset('声音参数', html`
      <div class="form-stack" data-part="params"></div>`)}`);
  const part = name => host.querySelector('[data-part="' + name + '"]');

  function drawModel() {
    const options = state.models.map(model => ({value: model.id, label: model.name + (isReady(model) ? '' : '（未就绪）'),
      disabled: !isReady(model) && model.id !== config.model_id}));
    part('model').innerHTML = String(select('model_id', '模型', options, config.model_id, {required: true}));
  }

  function drawRuntime() {
    const model = modelOf(config.model_id);
    if (!model.backends.includes(config.runtime.backend)) config.runtime = {backend: model.backends[0], device: ''};
    const backend = state.backends[config.runtime.backend];
    const devices = backend?.state === 'ready' ? backend.devices : [];
    const options = devices.map(device => ({value: device.id, label: deviceLabel(device)}));
    if (config.runtime.device && !devices.some(device => device.id === config.runtime.device)) {
      options.push({value: config.runtime.device, label: config.runtime.device + (backend?.state === 'ready' ? '（未检测到）' : '')});
    }
    if (!config.runtime.device) config.runtime.device = (devices.find(device => device.id === 'cpu') ?? devices[0])?.id ?? '';
    part('runtime').innerHTML = String(html`
      ${select('backend', '推理后端', model.backends.map(id => ({value: id, label: backendLabel(id)})), config.runtime.backend)}
      ${select('device', '设备', options.length ? options : [{value: '', label: '没有可用的设备', disabled: true}],
        config.runtime.device, {required: true})}`);
    const hint = backend?.state === 'checking' ? html`正在检测运行环境…` : backend?.state === 'unavailable' ?
      html`${backend.label} 不可用：${backend.message}，详情见${link('「运行环境」', 'runtime')}` : '';
    part('runtime-hint').innerHTML = String(hint);
    part('runtime-hint').hidden = !hint;
  }

  function paramField(model, param) {
    const value = config.params[param.key];
    const label = html`${param.label}${param.help && help(param.help)}`;
    if (param.kind === 'choice') {
      return select(param.key, label, choiceOptions(param, config.runtime.backend, value), value, {required: true});
    }
    if (param.kind === 'speaker') {
      const speakers = speakersFor(model, config.params.language);
      return select(param.key, label, speakers.length ? speakers : [{value: '', label: '这个语言没有可用的音色', disabled: true}],
        value, {required: true});
    }
    if (param.kind === 'text') {
      return textarea(param.key, param.required ? label : html`${label}（可选）`, value,
        {maxlength: 4096, rows: 3, placeholder: param.placeholder, required: param.required});
    }
    if (param.kind === 'flag') return checkbox(param.key, label, value);
    if (!state.samples.length) {
      return html`<div class="field"><span class="label">${label}</span>
        <div class="callout">样本库还没有样本，${link('前往「样本库」', 'samples')}</div></div>`;
    }
    const options = [{value: '', label: '选择样本…', disabled: true}, ...state.samples.map(sample =>
      ({value: sample.id, label: [sample.name, seconds(sample.duration), SOURCES[sample.source]].join(' · ')}))];
    return html`${select(param.key, label, options, value, {required: true})}<div class="sample-preview" data-part="sample"></div>`;
  }

  function drawSample() {
    const target = part('sample');
    if (!target) return;
    const sample = sampleOf(config.params.sample_id);
    target.innerHTML = sample ? String(html`<audio controls preload="none" src="${sampleURL(sample.id)}"></audio>
      ${sample.transcript ? quote(sample.transcript) : html`<p class="hint warn">这份样本没有逐字稿</p>`}`) : '';
  }

  function drawParams() {
    const model = modelOf(config.model_id);
    config.params = resolveParams(model, config.params, config.runtime.backend);
    part('params').innerHTML = String(join(model.params.map(param => paramField(model, param)), ''));
    drawSample();
  }

  function changeModel(id) {
    config.params = carry(config.params, modelOf(id));
    config.model_id = id;
    drawRuntime();
    drawParams();
  }

  host.addEventListener('input', event => {
    const element = event.target;
    const key = element.name;
    if (key === 'name') {
      config.name = element.value;
    } else if (key === 'model_id') {
      changeModel(element.value);
    } else if (key === 'backend') {
      config.runtime = {backend: element.value, device: ''};
      drawRuntime();
      drawParams();
    } else if (key === 'device') {
      config.runtime.device = element.value;
    } else if (key in config.params) {
      config.params[key] = element.type === 'checkbox' ? element.checked : element.value;
      if (key === 'language') drawParams();
      if (key === 'sample_id') drawSample();
    } else {
      return;
    }
    onChange();
  });

  // Redraw everything but the name, for when the models, backends or samples have changed.
  function draw() {
    drawModel();
    drawRuntime();
    drawParams();
  }
  draw();
  return {draw};
}

// A configuration (from the studio or a generated sample) becomes a voice; the name is asked for here.
export function saveAsVoice(config, {name = '', saved = () => {}} = {}) {
  openDialog({
    title: '另存为新语音',
    content: input('name', '名称', name, {required: true, maxlength: 100, autocomplete: 'off'}),
    submit: async data => {
      const voice = await api('voices', 'POST', {name: data.get('name'), model_id: config.model_id,
        runtime: config.runtime, params: config.params});
      saved(voice);
      return '已保存为语音「' + voice.name + '」';
    },
  });
}

// The voice dialog: new, edited or copied voices.
export function openVoiceDialog({voice = null, preset = null} = {}) {
  const config = voice ? configOf(voice) : preset?.runtime ? structuredClone(preset) : blankConfig(preset ?? {});
  if (!config || !modelOf(config.model_id)) {
    notice('先在「模型」准备一个模型。', true);
    return;
  }
  const {body} = openDialog({title: voice ? '编辑语音' : '新建语音', content: '', wide: true, label: voice ? '保存' : '创建',
    submit: async () => {
      await api(voice ? 'voices/' + voice.id : 'voices', voice ? 'PUT' : 'POST', config);
      return voice ? '已保存' : '已创建语音';
    }});
  voiceEditor(body, config, {voiceId: voice?.id});
}
