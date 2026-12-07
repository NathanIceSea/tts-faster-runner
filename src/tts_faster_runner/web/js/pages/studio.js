// 试听与生成: tune a voice configuration and compare what each version renders.
// The configuration is the voice form without its name. It starts from a saved voice or from scratch
// (自定义), and becomes a voice only through 另存为新语音, which asks for the name. Saved voices are not changed here.

import {api, byId, generationURL, html, isReady, modelOf, refresh, rerender, runtimeLabel, seconds, state, time,
  voiceOf} from '../lib.js';
import {badge, button, emptyCard, facts, icon, item, link, notice, openDialog, pageHead, pairs, quote, syncChildren,
  textarea} from '../ui.js';
import {blankConfig, configOf, sameConfig, saveAsVoice, voiceEditor} from '../voice.js';
import {sampleFields, sampleMetadata} from './samples.js';

const STORE = 'tts-studio';

// config: the model, runtime and params being tuned; source: the saved voice they were last imported from
// ('' after 自定义 or when nothing was imported); text: what to read; typed: the text is the user's own,
// not the sample sentence for the language. The source stays in the page: generations record only the configuration.
const studio = {config: null, source: '', text: '', typed: false};
try {
  Object.assign(studio, JSON.parse(localStorage.getItem(STORE)) ?? {});
} catch {
  // A damaged entry is replaced on the next change.
}
const keep = () => localStorage.setItem(STORE, JSON.stringify(studio));
const settings = config => ({model_id: config.model_id, runtime: {...config.runtime}, params: {...config.params}});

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
  studio.config = settings(config);
  studio.source = source;
  failure = '';
  editor = null;
  keep();
}

// What the editor's choices depend on; when it changes, the editor redraws.
const basis = () => JSON.stringify([
  Object.entries(state.backends).map(([id, backend]) => [id, backend.state, backend.devices?.map(device => device.id),
    backend.unavailable_languages]),
  state.models.map(model => [model.id, model.status.state, model.speakers.length]),
  state.samples.map(sample => [sample.id, sample.name, Boolean(sample.transcript)]),
]);

function ensureConfig() {
  if (modelOf(studio.config?.model_id)) return;
  const voice = state.voices.find(entry => !entry.problem);
  if (voice) useConfig(configOf(voice), voice.id);
  else useConfig(blankConfig(), '');
}

// Layout: the form on the left, results on the right; each fills the page height and scrolls on its own.

function layout() {
  return html`${pageHead('试听与生成')}
    <div class="studio">
      <form class="card studio-form">
        <div class="studio-head">
          <select name="source" aria-label="导入语音"></select>
          <button type="button" class="button" data-part="import">导入</button>
          <span data-part="edited"></span>
        </div>
        <div class="studio-body">
          <div class="studio-config"></div>
          <div class="studio-text">${textarea('input', '朗读文本', studio.text, {required: true, maxlength: 4096, rows: 5})}</div>
        </div>
        <div class="studio-run">
          <button type="submit" class="button primary">${icon('play')}<span>生成</span></button>
          <span class="hint" data-part="hint"></span>
          <span class="studio-save">${button('另存为新语音', 'studio-save')}</span>
          <p class="error" data-part="error" role="alert" hidden></p>
        </div>
      </form>
      <div class="studio-results">
        <div class="results"></div>
        <div class="card empty" data-part="empty"><p>还没有生成结果</p></div>
      </div>
    </div>`;
}

function resultItem(entry) {
  return item({
    key: entry.id,
    title: entry.model_name,
    meta: [runtimeLabel(entry.runtime),
      facts([seconds(entry.duration), 'RTF ' + (entry.rtf ?? 0).toFixed(2), '种子 ' + entry.seed, time(entry.created_at)])],
    body: html`${pairs(entry.summary)}${quote(entry.text)}
      <audio controls preload="metadata" data-id="${entry.id}" src="${generationURL(entry.id)}"></audio>`,
    actions: [button('载入配置', 'studio-load', {id: entry.id}), button('保存为样本', 'generation-save', {id: entry.id}),
      button('丢弃', 'generation-discard', {id: entry.id})],
  });
}

const part = name => root.querySelector('[data-part="' + name + '"]');

// 已改动 compares with the voice picked in the import choice, and only once something was imported from a voice;
// under 自定义 it never shows.
function showEdited() {
  const picked = voiceOf(root.querySelector('.studio-form').elements.source.value);
  const edited = Boolean(studio.source && picked) && !sameConfig(studio.config, picked);
  part('edited').innerHTML = String(edited ? badge('已改动', 'warn') : '');
}

// Update everything around the editor without redrawing it, so typing and playback continue.
function update() {
  const config = studio.config;
  const form = root.querySelector('.studio-form');
  if (studio.source && !voiceOf(studio.source)) studio.source = '';

  // The import choice keeps what the user picked until the voices or the source change.
  const choice = form.elements.source;
  const voices = JSON.stringify(state.voices.map(voice => [voice.id, voice.name]));
  if (voices !== shownVoices || studio.source !== shownSource) {
    const picked = studio.source !== shownSource ? studio.source : choice.value;
    choice.innerHTML = String(html`<option value="">自定义</option>
      ${state.voices.map(voice => html`<option value="${voice.id}">${voice.name}</option>`)}`);
    choice.value = voiceOf(picked) ? picked : '';
    shownVoices = voices;
    shownSource = studio.source;
  }
  showEdited();

  // Until the user types, the text is the sample sentence for the chosen language.
  if (!studio.typed) {
    const text = modelOf(config.model_id)?.sample_texts?.[config.params.language] ?? '';
    studio.text = text;
    if (form.elements.input.value !== text) form.elements.input.value = text;
  }

  const run = form.querySelector('[type=submit]');
  run.disabled = generating;
  run.querySelector('span').textContent = generating ? '正在生成…' : '生成';
  const cold = state.loaded[config.runtime.device]?.model_id !== config.model_id;
  part('hint').textContent = !generating && cold ? '模型尚未加载' : '';
  part('error').textContent = failure;
  part('error').hidden = !failure;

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
  if (!state.models.some(isReady)) {
    page.innerHTML = String(html`${pageHead('试听与生成')}${emptyCard('还没有可用的模型', link('前往「模型」', 'models'))}`);
    editor = null;
    return;
  }
  ensureConfig();
  if (!page.querySelector('.studio')) {
    page.innerHTML = String(layout());
    editor = null;
    shownSource = null;
    shownVoices = '';
    bind();
  }
  if (!editor || editorBasis !== basis()) {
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
    const result = await api('generations', 'POST', {...settings(studio.config), input: studio.text});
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
    title: '保存为样本',
    content: sampleFields({transcript: entry.text}),
    submit: async data => {
      await api('generations/' + entry.id + '/save', 'POST', sampleMetadata(data));
      await api('generations/' + entry.id, 'DELETE');
      return '已保存到样本库';
    },
  });
}

export default {
  title: '试听与生成',
  icon: 'studio',
  live: true,
  render,
  actions: {
    // Once saved, the new voice is what the configuration was imported from.
    'studio-save': () => saveAsVoice(studio.config, {saved: voice => {
      studio.source = voice.id;
      keep();
    }}),
    // Only the configuration changes; the import choice stays, so 已改动 still compares with it.
    'studio-load': id => {
      useConfig(byId(state.generations, id), studio.source);
      rerender();
      notice('已载入这次生成的配置');
    },
    'generation-save': id => saveGeneration(byId(state.generations, id)),
    'generation-discard': async id => {
      await api('generations/' + id, 'DELETE');
      await refresh();
    },
  },
};
