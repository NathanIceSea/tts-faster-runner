// 样本库: recorded, uploaded and generated audio, used as reference audio for cloning.

import {t} from '../i18n.js';
import {SOURCE_KEYS, api, go, html, isReady, runtimeLabel, sampleOf, sampleURL, seconds, sourceLabel, state, time} from '../lib.js';
import {badge, button, confirmDelete, emptyCard, facts, input, item, list, notice, openDialog, pageHead, pairs,
  select, textarea} from '../ui.js';
import {configPairs, saveAsVoice} from '../voice.js';
import {useConfig} from './studio.js';

const filter = {source: '', model: ''};

export const sampleFields = (sample = {}) => html`
  ${input('name', t('samples.name'), sample.name ?? '', {required: true, maxlength: 100})}
  ${textarea('transcript', t('samples.transcript'), sample.transcript ?? '', {maxlength: 4096})}
  ${textarea('note', t('samples.note'), sample.note ?? '', {maxlength: 4096, rows: 2, placeholder: t('samples.notePlaceholder')})}`;

export const sampleMetadata = data => ({name: data.get('name'), transcript: data.get('transcript'), note: data.get('note')});

// A generated sample keeps the configuration it was rendered with; a complete one can become a voice again.
const complete = origin => Boolean(origin?.model_id && origin.runtime && origin.params);

function sampleItem(sample, clone) {
  const id = sample.id;
  const origin = sample.origin;
  return item({
    key: id,
    title: sample.name,
    badges: badge(sourceLabel(sample.source)),
    meta: [facts([seconds(sample.duration), sample.sample_rate / 1000 + ' kHz', time(sample.created_at)]),
      origin && facts([origin.model_name, origin.runtime && runtimeLabel(origin.runtime),
        origin.seed !== undefined && origin.seed !== null && t('studio.seed', {seed: origin.seed})]),
      sample.note && html`<span class="note">${sample.note}</span>`],
    body: html`${pairs(configPairs(origin))}
      <audio controls preload="none" src="${sampleURL(id)}"></audio>
      ${sample.transcript ? html`<details><summary>${t('samples.transcript')}</summary><p>${sample.transcript}</p></details>` :
        html`<p class="hint">${t('samples.noTranscript')}</p>`}`,
    actions: [clone && button(t('samples.clone'), 'sample-clone', {id}),
      complete(origin) && button(t('voice.saveAsTitle'), 'sample-voice', {id}), button(t('common.edit'), 'sample-edit', {id}),
      button(t('common.delete'), 'sample-delete', {id, kind: 'danger'})],
  });
}

function filters(models) {
  const all = [{value: '', label: t('common.all')}];
  return html`<div class="filters">
    ${select('source', t('samples.source'), all.concat(SOURCE_KEYS.map(value => ({value, label: sourceLabel(value)}))), filter.source)}
    ${models.size > 0 && select('model', t('samples.model'), all.concat([...models].map(([value, label]) => ({value, label}))),
      filter.model)}
  </div>`;
}

function render(root) {
  const models = new Map();
  for (const sample of state.samples) {
    if (sample.origin?.model_id) models.set(sample.origin.model_id, sample.origin.model_name);
  }
  // A model filter whose last sample is gone has no option left to show it by; fall back to all models.
  if (!models.has(filter.model)) filter.model = '';
  const shown = state.samples.filter(sample => (!filter.source || sample.source === filter.source) &&
    (!filter.model || sample.origin?.model_id === filter.model));
  const clone = state.models.some(model => model.params.some(param => param.kind === 'sample'));
  const actions = html`${button(t('samples.record'), 'sample-record')}${button(t('samples.upload'), 'sample-upload', {kind: 'primary'})}`;
  root.innerHTML = String(html`${pageHead(t('page.samples'), actions)}${state.samples.length ? html`${filters(models)}${shown.length ?
    list(shown.map(sample => sampleItem(sample, clone))) : emptyCard(t('samples.emptyFiltered'))}` : emptyCard(t('samples.empty'))}`);
  root.querySelectorAll('.filters select').forEach(element => element.addEventListener('change', () => {
    filter[element.name] = element.value;
    render(root);
  }));
}

// Try the sample as reference audio in the studio, with the first ready model that clones.
function cloneSample(sample) {
  const model = state.models.find(entry => isReady(entry) && entry.params.some(param => param.kind === 'sample'));
  if (!model) {
    notice(t('samples.needCloneModel'), true);
    return;
  }
  const params = {sample_id: sample.id};
  if (sample.origin?.params?.language) params.language = sample.origin.params.language;
  useConfig({name: sample.name, model_id: model.id, runtime: {}, params}, '');
  go('studio');
}

function wav(buffer) {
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
    const value = Math.max(-1, Math.min(1, channel[index]));
    out.setInt16(44 + index * 2, Math.round(value * (value < 0 ? 32768 : 32767)), true);
  }
  return new Blob([bytes], {type: 'audio/wav'});
}

function recordSample() {
  let recorder;
  let stream;
  let recording;
  let url;
  let limit;
  let active = true;
  const stopTracks = () => stream?.getTracks().forEach(track => track.stop());
  const {body, submitButton} = openDialog({
    title: t('samples.record'),
    content: html`${sampleFields()}<div class="recorder"><button type="button" class="button" data-part="toggle">${t('samples.startRecording')}</button>
      <p class="hint" data-part="status" aria-live="polite"></p><audio controls hidden></audio></div>`,
    label: t('common.save'),
    submit: data => {
      if (!recording) throw new Error(t('samples.recordRequired'));
      data.set('file', recording, 'recording.wav');
      data.set('source', 'recorded');
      return api('samples', 'POST', data).then(() => t('studio.savedSample'));
    },
    onClose: () => {
      active = false;
      clearTimeout(limit);
      if (recorder?.state === 'recording') recorder.stop();
      stopTracks();
      if (url) URL.revokeObjectURL(url);
    },
  });
  const trigger = body.querySelector('[data-part=toggle]');
  const status = body.querySelector('[data-part=status]');
  const player = body.querySelector('.recorder audio');
  submitButton.disabled = true;
  trigger.addEventListener('click', async () => {
    if (recorder?.state === 'recording') {
      trigger.disabled = true;
      recorder.stop();
      return;
    }
    trigger.disabled = true;
    submitButton.disabled = true;
    try {
      if (!navigator.mediaDevices || !window.MediaRecorder) throw new Error(t('samples.micUnavailable'));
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
          if (buffer.duration < 0.25) throw new Error(t('samples.recordTooShort'));
          recording = wav(buffer);
          if (url) URL.revokeObjectURL(url);
          url = URL.createObjectURL(recording);
          player.src = url;
          player.hidden = false;
          status.textContent = t('samples.recorded');
        } catch (error) {
          status.textContent = error.message;
        } finally {
          if (context) await context.close().catch(() => {});
          if (active) {
            trigger.disabled = false;
            trigger.textContent = t('samples.recordAgain');
            submitButton.disabled = !recording;
          }
        }
      };
      recorder.start();
      limit = setTimeout(() => { if (recorder.state === 'recording') recorder.stop(); }, 119000);
      trigger.disabled = false;
      trigger.textContent = t('samples.stopRecording');
      status.textContent = t('samples.recording');
    } catch (error) {
      stopTracks();
      status.textContent = error.message;
      trigger.disabled = false;
      submitButton.disabled = !recording;
    }
  });
}

export default {
  title: () => t('page.samples'),
  icon: 'samples',
  render,
  actions: {
    'sample-record': recordSample,
    'sample-upload': () => openDialog({
      title: t('samples.upload'),
      content: html`${sampleFields()}
        <label class="field"><span class="label">${t('samples.wavFile')}</span><input name="file" type="file" accept=".wav,audio/wav" required>
        <span class="hint">${t('samples.wavHint')}</span></label>`,
      label: t('samples.uploadAction'),
      submit: data => api('samples', 'POST', data).then(() => t('studio.savedSample')),
    }),
    'sample-edit': id => openDialog({
      title: t('samples.editTitle'),
      content: sampleFields(sampleOf(id)),
      submit: data => api('samples/' + id, 'PUT', sampleMetadata(data)).then(() => t('common.saved')),
    }),
    'sample-delete': id => confirmDelete({title: t('samples.deleteTitle'), path: 'samples/' + id, done: t('samples.deleted'),
      question: t('samples.deleteQuestion', {name: sampleOf(id).name})}),
    'sample-clone': id => cloneSample(sampleOf(id)),
    'sample-voice': id => saveAsVoice(sampleOf(id).origin, {name: sampleOf(id).name}),
  },
};
