// 试听与生成: tune a voice configuration and compare what each version renders.
// The configuration is the voice form without its name. It starts from a saved voice or from scratch
// (自定义), and becomes a voice only through 另存为新语音, which asks for the name. Saved voices are not changed here.

import {t} from '../i18n.js';
import {api, byId, generationURL, html, modelOf, physicalDevice, refresh, rerender, runtimeLabel, seconds, state, time,
  usable, voiceOf} from '../lib.js';
import {read, write} from '../store.js';
import {badge, button, emptyCard, facts, icon, input, item, link, notice, openDialog, pageHead, pairs, quote,
  syncChildren, textarea} from '../ui.js';
import {blankConfig, configOf, configPairs, sameConfig, saveAsVoice, voiceEditor} from '../voice.js';
import {sampleFields, sampleMetadata} from './samples.js';

const STORE = 'tts-studio';
const SEED_MAX = 2 ** 31 - 2;

// config: the model, runtime and params being tuned; source: the saved voice they were last imported from
// ('' after 自定义 or when nothing was imported); text: what to read; typed: the text is the user's own,
// not the sample sentence for the language; seed: the seed to render with, '' for a new random one each time.
// The source stays in the page: generations record only the configuration and the seed.
const studio = {config: null, source: '', text: '', typed: false, seed: ''};
try {
  Object.assign(studio, JSON.parse(read(STORE)) ?? {});
} catch {
  // A damaged entry is replaced on the next change.
}
const keep = () => write(STORE, JSON.stringify(studio));
const settings = config => ({model_id: config.model_id, runtime: {...config.runtime}, params: {...config.params}});

let restoringDevice = Boolean(studio.config?.runtime?.device);
let root = null;
let editor = null;
let editorBasis = '';
let shownSource = null;
let shownVoices = '';
let generating = false;
let failure = '';
let autoplay = '';

// Replace the configuration being tuned. Pages call this before opening the studio.
export function useConfig(config, source = '') {
  restoringDevice = false;
  studio.config = settings(config);
  studio.source = source;
  failure = '';
  editor = null;
  keep();
}

// What the editor's choices depend on; when it changes, the editor redraws.
const basis = () => JSON.stringify([
  state.hardware.state, state.hardware.gpus,
  Object.entries(state.backends).map(([id, backend]) => [id, backend.state, backend.devices,
    backend.unavailable_languages]),
  state.models.map(model => [model.id, model.status.state, model.speakers.length]),
  state.samples.map(sample => [sample.id, sample.name, Boolean(sample.transcript)]),
]);

// Only the browser's draft can drop a stale choice. Explicit imports keep the original binding.
function restoreDevice(runtime) {
  if (state.hardware.state !== 'ready') return;
  const backend = state.backends[runtime.backend];
  const missing = !physicalDevice(runtime.device);
  if (!missing && ['checking', 'error'].includes(backend?.state)) return;
  if (missing || (backend?.state === 'ready' && !byId(backend.devices, runtime.device))) runtime.device = '';
  restoringDevice = false;
}

function ensureConfig() {
  if (modelOf(studio.config?.model_id)) {
    if (restoringDevice) restoreDevice(studio.config.runtime);
    return;
  }
  const voice = state.voices.find(entry => !entry.problem || entry.checking);
  if (voice) useConfig(configOf(voice), voice.id);
  else {
    const config = blankConfig();
    if (config) useConfig(config);
    else studio.config = null;
  }
}

// Layout: the form on the left, results on the right; each fills the page height and scrolls on its own.

function layout() {
  return html`${pageHead(t('page.studio'))}
    <div class="studio">
      <div data-part="no-models">${emptyCard(t('voices.noModels'), link(t('voices.goModels'), 'models'))}</div>
      <form class="card studio-form">
        <div class="studio-head">
          <select name="source" aria-label="${t('studio.importLabel')}"></select>
          <button type="button" class="button" data-part="import">${t('studio.import')}</button>
          <span data-part="edited"></span>
        </div>
        <div class="studio-body">
          <div class="studio-config"></div>
          <div class="studio-missing" data-part="missing">${link(t('voices.goModels'), 'models')}</div>
          <div class="studio-text">${textarea('input', t('studio.text'), studio.text, {required: true, maxlength: 4096, rows: 5})}
            ${input('seed', t('studio.seedField'), studio.seed, {type: 'number', min: 0, max: SEED_MAX, step: 1,
              inputmode: 'numeric', autocomplete: 'off', placeholder: t('studio.seedRandom')})}</div>
        </div>
        <div class="studio-run">
          <button type="submit" class="button primary">${icon('play')}<span>${t('studio.generate')}</span></button>
          <span class="hint" data-part="hint"></span>
          <span class="studio-save">${button(t('voice.saveAsTitle'), 'studio-save')}</span>
          <p class="error" data-part="error" role="alert" hidden></p>
        </div>
      </form>
      <div class="studio-results">
        <div class="results"></div>
        <div class="card empty" data-part="empty"><p>${t('studio.empty')}</p></div>
      </div>
    </div>`;
}

function resultItem(entry) {
  return item({
    key: entry.id,
    title: entry.model_name,
    meta: [runtimeLabel(entry.runtime),
      facts([seconds(entry.duration), 'RTF ' + (entry.rtf ?? 0).toFixed(2), t('studio.seed', {seed: entry.seed}), time(entry.created_at)])],
    body: html`${pairs(configPairs(entry))}${quote(entry.text)}
      <audio controls preload="metadata" data-id="${entry.id}" src="${generationURL(entry.id)}"></audio>`,
    actions: [button(t('studio.loadConfig'), 'studio-load', {id: entry.id}),
      button(t('studio.saveSample'), 'generation-save', {id: entry.id, disabled: !entry.saveable,
        title: entry.saveable ? '' : t('studio.tooLong')}),
      button(t('studio.discard'), 'generation-discard', {id: entry.id})],
  });
}

const part = name => root.querySelector('[data-part="' + name + '"]');

// 已改动 compares with the voice picked in the import choice, and only once something was imported from a voice;
// under 自定义 it never shows.
function showEdited() {
  const picked = voiceOf(root.querySelector('.studio-form').elements.source.value);
  const edited = Boolean(studio.source && picked) && !sameConfig(studio.config, picked);
  part('edited').innerHTML = String(edited ? badge(t('studio.edited'), 'warn') : '');
}

// Update everything around the editor without redrawing it, so typing and playback continue.
function update() {
  updateResults();
  const config = studio.config;
  const form = root.querySelector('.studio-form');
  form.hidden = !config;
  part('no-models').hidden = Boolean(config);
  if (!config) return;
  if (studio.source && !voiceOf(studio.source)) studio.source = '';

  // The import choice keeps what the user picked until the voices or the source change.
  const choice = form.elements.source;
  const voices = JSON.stringify(state.voices.map(voice => [voice.id, voice.name]));
  if (voices !== shownVoices || studio.source !== shownSource) {
    const picked = studio.source !== shownSource ? studio.source : choice.value;
    choice.innerHTML = String(html`<option value="">${t('studio.custom')}</option>
      ${state.voices.map(voice => html`<option value="${voice.id}">${voice.name}</option>`)}`);
    choice.value = voiceOf(picked) ? picked : '';
    shownVoices = voices;
    shownSource = studio.source;
  }
  showEdited();

  if (form.elements.seed.value !== studio.seed) form.elements.seed.value = studio.seed;

  // Until the user types, the text is the sample sentence for the chosen language.
  if (!studio.typed) {
    const text = modelOf(config.model_id)?.sample_texts?.[config.params.language] ?? '';
    studio.text = text;
    if (form.elements.input.value !== text) form.elements.input.value = text;
  }

  const run = form.querySelector('[type=submit]');
  const ready = usable(modelOf(config.model_id));
  part('missing').hidden = ready;
  run.disabled = generating || !ready;
  form.querySelector('[data-action="studio-save"]').disabled = !ready;
  run.querySelector('span').textContent = generating ? t('studio.generating') : t('studio.generate');
  const cold = state.loaded[config.runtime.device]?.model_id !== config.model_id;
  part('hint').textContent = ready && !generating && cold ? t('studio.modelCold') : '';
  part('error').textContent = failure;
  part('error').hidden = !failure;
}

function updateResults() {
  const results = root.querySelector('.results');
  syncChildren(results, state.generations, entry => entry.id, resultItem);
  part('empty').hidden = Boolean(state.generations.length);
  if (autoplay) {
    const player = results.querySelector('audio[data-id="' + autoplay + '"]');
    player?.scrollIntoView({block: 'nearest'});
    player?.play().catch(() => {});
    autoplay = '';
  }
}

function bind() {
  const form = root.querySelector('.studio-form');
  form.addEventListener('submit', event => {
    event.preventDefault();
    generate();
  });
  form.elements.input.addEventListener('input', event => {
    studio.text = event.target.value;
    studio.typed = Boolean(studio.text.trim());
    keep();
  });
  form.elements.seed.addEventListener('input', event => {
    studio.seed = event.target.value.trim();
    keep();
  });
  form.elements.source.addEventListener('change', showEdited);
  // 自定义 starts over from the current model's defaults; a voice brings its whole configuration.
  part('import').addEventListener('click', () => {
    const voice = voiceOf(form.elements.source.value);
    if (voice) useConfig(configOf(voice), voice.id);
    else useConfig(blankConfig({model_id: studio.config.model_id}), '');
    rerender();
  });
}

function render(page) {
  root = page;
  ensureConfig();
  if (!page.querySelector('.studio')) {
    page.innerHTML = String(layout());
    editor = null;
    shownSource = null;
    shownVoices = '';
    bind();
  }
  if (studio.config && (!editor || editorBasis !== basis())) {
    editorBasis = basis();
    editor = voiceEditor(page.querySelector('.studio-config'), studio.config, {basics: false, onChange: () => {
      keep();
      update();
    }});
    keep();
  }
  update();
}

async function generate() {
  if (generating) return;
  generating = true;
  failure = '';
  update();
  try {
    const result = await api('generations', 'POST', {...settings(studio.config), input: studio.text,
      seed: studio.seed === '' ? null : Number(studio.seed)});
    autoplay = result.id;
    await refresh(false);
  } catch (error) {
    failure = error.message;
  } finally {
    generating = false;
    if (root.querySelector('.studio')) update();
  }
}

function saveGeneration(entry) {
  openDialog({
    title: t('studio.saveSample'),
    content: sampleFields({transcript: entry.text}),
    // The service keeps it as a sample and removes it from the generations in one step.
    submit: async data => {
      await api('generations/' + entry.id + '/save', 'POST', sampleMetadata(data));
      return t('studio.savedSample');
    },
  });
}

export default {
  title: () => t('page.studio'),
  icon: 'studio',
  live: true,
  render,
  actions: {
    // Once saved, the new voice is what the configuration was imported from.
    'studio-save': () => saveAsVoice(studio.config, {saved: voice => {
      studio.source = voice.id;
      keep();
    }}),
    // Keep both run inputs, including an empty seed and the current language's example sentence.
    'studio-load': id => {
      const entry = byId(state.generations, id);
      studio.typed = true;
      useConfig(entry, studio.source);
      rerender();
      notice(t('studio.loadedConfig'));
    },
    'generation-save': id => saveGeneration(byId(state.generations, id)),
    'generation-discard': async id => {
      await api('generations/' + id, 'DELETE');
      await refresh();
    },
  },
};
