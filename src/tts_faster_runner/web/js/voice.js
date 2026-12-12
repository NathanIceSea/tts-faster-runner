// Voice configurations: a model, the runtime environment it runs in and the voice params it takes.
// A saved voice is a named configuration; the studio tunes one before (or without) saving it.
// The editor here is the one form for both.

import {t} from './i18n.js';
import {api, backendState, deviceLabel, deviceName, html, isReady, join, modelOf, offered, sampleOf, sampleURL, seconds,
  sourceLabel, state, usable} from './lib.js';
import {checkbox, copyButton, facts, fieldset, help, input, link, notice, openDialog, quote, select,
  textarea} from './ui.js';

const empty = value => value === undefined || value === null || value === '' || value === false;

// A configuration holds exactly what the voices API takes.
export const configOf = voice => ({name: voice.name, model_id: voice.model_id, runtime: {...voice.runtime},
  params: {...voice.params}});

// A configuration for the given model, or the first usable one; null when no model is usable.
export function blankConfig({name = '', model_id = '', params = {}} = {}) {
  const model = modelOf(model_id) ?? state.models.find(usable);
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

// Descriptions. Names come from the model as the service sends them, in the page's language; stored
// configurations hold only values, so they read the same in either language.

const optionText = (param, value) => param.options.find(option => option.value === value)?.label ?? value;
const speakerText = (model, value) => model.speakers.find(speaker => speaker.value === value)?.label ?? value;

export function paramText(model, param, value) {
  if (empty(value)) return '';
  if (param.kind === 'choice') return optionText(param, value);
  if (param.kind === 'speaker') return speakerText(model, value);
  if (param.kind === 'sample') return t('voice.sampleRef', {name: sampleOf(value)?.name ?? t('voice.sampleDeleted')});
  if (param.kind === 'flag') return param.label;
  return t('voice.quote', {text: value.length > 40 ? value.slice(0, 40) + '…' : value});
}

export const paramsSummary = (model, params) => facts(model.params.map(param => paramText(model, param, params[param.key])));

// Label-value pairs for the configuration a generation or a generated sample was rendered with. The reference
// audio is named as it was then; the sample may have been renamed or deleted since.
export function configPairs(entry) {
  const model = modelOf(entry?.model_id);
  if (!model || !entry.params) return [];
  return model.params.map(param => {
    const value = entry.params[param.key];
    if (empty(value)) return null;
    const text = param.kind === 'choice' ? optionText(param, value) : param.kind === 'speaker' ? speakerText(model, value) :
      param.kind === 'sample' ? entry.sample_name ?? sampleOf(value)?.name ?? t('voice.sampleDeleted') :
        param.kind === 'flag' ? t('common.yes') : value;
    return [param.label, text];
  }).filter(Boolean);
}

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
  const label = backend?.label ?? id;
  return backend?.state === 'ready' ? label : t('voice.backendState', {label, state: backendState(backend?.state ?? 'checking')});
}

// A language whose libraries are missing stays listed but can only be kept, not newly picked.
// The backend names the missing library by id.
function choiceOptions(param, backendId, current) {
  const backend = state.backends[backendId];
  const blocked = param.key === 'language' ? backend?.unavailable_languages ?? {} : {};
  return param.options.map(option => {
    const id = blocked[option.value];
    if (!id) return option;
    const library = backend.libraries.find(entry => entry.id === id)?.label ?? id;
    return {...option, label: t('voice.optionRequires', {label: option.label, library}), disabled: option.value !== current};
  });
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
      result[param.key] = (!isReady(model) && value) || speakers.some(speaker => speaker.value === value)
        ? value : speakers[0]?.value ?? '';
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
    ${basics && fieldset(t('voice.sectionBasic'), html`
      ${input('name', t('voice.name'), config.name, {required: true, maxlength: 100, autocomplete: 'off'})}
      ${voiceId && html`<div class="field"><span class="label">ID</span>
        <span class="id-line"><code>${voiceId}</code>${copyButton(voiceId, t('common.copyId'))}</span></div>`}`)}
    ${fieldset(t('voice.sectionRuntime'), html`
      <div data-part="model"></div>
      <div class="grid-2" data-part="runtime"></div>
      <p class="hint" data-part="runtime-hint" hidden></p>`)}
    ${fieldset(t('voice.sectionParams'), html`
      <div class="form-stack" data-part="params"></div>`)}`);
  const part = name => host.querySelector('[data-part="' + name + '"]');

  function drawModel() {
    const options = state.models.map(model => ({value: model.id,
      label: !model.backends.some(offered) ? t('voice.modelUnsupported', {name: model.name}) :
        isReady(model) ? model.name : t('voice.modelNotReady', {name: model.name}),
      disabled: !usable(model) && model.id !== config.model_id}));
    part('model').innerHTML = String(select('model_id', t('voice.model'), options, config.model_id, {required: true}));
  }

  function drawRuntime() {
    const model = modelOf(config.model_id);
    if (!model.backends.includes(config.runtime.backend)) {
      config.runtime = {backend: model.backends.find(offered) ?? model.backends[0], device: ''};
    }
    const backend = state.backends[config.runtime.backend];
    const devices = backend?.state === 'ready' ? backend.devices : [];
    const options = devices.map(device => ({value: device.id, label: deviceLabel(device)}));
    if (config.runtime.device && !devices.some(device => device.id === config.runtime.device)) {
      const device = deviceName(config.runtime.device);
      const unavailable = ['ready', 'unsupported', 'unavailable'].includes(backend?.state);
      const label = !device ? t('voice.deviceMissing') :
        unavailable && state.hardware.state === 'ready' ? t('voice.deviceUnavailable', {device}) : device;
      options.push({value: config.runtime.device, label, disabled: true});
    }
    if (!config.runtime.device) config.runtime.device = (devices.find(device => device.id === 'cpu') ?? devices[0])?.id ?? '';
    const placeholder = backend?.state === 'checking' ? backendState('checking') : t('voice.noDevices');
    part('runtime').innerHTML = String(html`
      ${select('backend', t('voice.backend'), model.backends.filter(id => offered(id) || id === config.runtime.backend)
        .map(id => ({value: id, label: backendLabel(id)})), config.runtime.backend)}
      ${select('device', t('voice.device'), options.length ? options : [{value: '', label: placeholder, disabled: true}],
        config.runtime.device, {required: true})}`);
    const hint = backend?.state === 'checking' ? html`${t('voice.checkingRuntime')}` :
      backend?.state === 'unsupported' ? html`${t('voice.backendUnsupported', {label: backend.label, message: backend.message})}` :
      ['unavailable', 'error'].includes(backend?.state) ?
      html`${t('voice.backendUnavailable', {label: backend.label, message: backend.message})}${link(t('voice.runtimeLink'), 'runtime')}` : '';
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
      if (!isReady(model) && value && !speakers.length) speakers.push({value, label: value});
      return select(param.key, label, speakers.length ? speakers : [{value: '', label: t('voice.noSpeakers'), disabled: true}],
        value, {required: true});
    }
    if (param.kind === 'text') {
      return textarea(param.key, param.required ? label : html`${label}${t('common.optionalSuffix')}`, value,
        {maxlength: 4096, rows: 3, placeholder: param.placeholder || null, required: param.required});
    }
    if (param.kind === 'flag') return checkbox(param.key, label, value);
    if (!state.samples.length) {
      return html`<div class="field"><span class="label">${label}</span>
        <div class="callout">${t('voice.noSamples')}${link(t('voice.goSamples'), 'samples')}</div></div>`;
    }
    const options = [{value: '', label: t('voice.selectSample'), disabled: true}, ...state.samples.map(sample =>
      ({value: sample.id, label: [sample.name, seconds(sample.duration), sourceLabel(sample.source)].join(' · ')}))];
    return html`${select(param.key, label, options, value, {required: true})}<div class="sample-preview" data-part="sample"></div>`;
  }

  function drawSample() {
    const target = part('sample');
    if (!target) return;
    const sample = sampleOf(config.params.sample_id);
    target.innerHTML = sample ? String(html`<audio controls preload="none" src="${sampleURL(sample.id)}"></audio>
      ${sample.transcript ? quote(sample.transcript) : html`<p class="hint warn">${t('voice.noTranscript')}</p>`}`) : '';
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
    title: t('voice.saveAsTitle'),
    content: input('name', t('voice.name'), name, {required: true, maxlength: 100, autocomplete: 'off'}),
    submit: async data => {
      const voice = await api('voices', 'POST', {name: data.get('name'), model_id: config.model_id,
        runtime: config.runtime, params: config.params});
      saved(voice);
      return t('voice.savedAs', {name: voice.name});
    },
  });
}

// The voice dialog: new, edited or copied voices.
export function openVoiceDialog({voice = null, preset = null} = {}) {
  const config = voice ? configOf(voice) : preset?.runtime ? structuredClone(preset) : blankConfig(preset ?? {});
  if (!config || !modelOf(config.model_id)) {
    notice(t('voice.needModel'), true);
    return;
  }
  const {body} = openDialog({title: voice ? t('voice.editTitle') : t('voice.newTitle'), content: '', wide: true,
    label: voice ? t('common.save') : t('common.create'),
    submit: async () => {
      await api(voice ? 'voices/' + voice.id : 'voices', voice ? 'PUT' : 'POST', config);
      return voice ? t('common.saved') : t('voice.created');
    }});
  voiceEditor(body, config, {voiceId: voice?.id});
}
