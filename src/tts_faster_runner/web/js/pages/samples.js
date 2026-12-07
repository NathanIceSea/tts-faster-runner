// 样本库: recorded, uploaded and generated audio, used as reference audio for cloning.

import {SOURCES, api, go, html, isReady, runtimeLabel, sampleOf, sampleURL, seconds, state, time} from '../lib.js';
import {badge, button, confirmDelete, emptyCard, facts, input, item, list, notice, openDialog, pageHead, pairs,
  select, textarea} from '../ui.js';
import {saveAsVoice} from '../voice.js';
import {useConfig} from './studio.js';

const filter = {source: '', model: ''};

export const sampleFields = (sample = {}) => html`
  ${input('name', '样本名称', sample.name ?? '', {required: true, maxlength: 100})}
  ${textarea('transcript', '逐字稿', sample.transcript ?? '', {maxlength: 4096})}
  ${textarea('note', '备注（可选）', sample.note ?? '', {maxlength: 4096, rows: 2, placeholder: '例如语言、录制条件或用途'})}`;

export const sampleMetadata = data => ({name: data.get('name'), transcript: data.get('transcript'), note: data.get('note')});

// A generated sample keeps the configuration it was rendered with; a complete one can become a voice again.
const complete = origin => Boolean(origin?.model_id && origin.runtime && origin.params);

function sampleItem(sample, clone) {
  const id = sample.id;
  const origin = sample.origin;
  return item({
    key: id,
    title: sample.name,
    badges: badge(SOURCES[sample.source]),
    meta: [facts([seconds(sample.duration), sample.sample_rate / 1000 + ' kHz', time(sample.created_at)]),
      origin && facts([origin.model_name, origin.runtime && runtimeLabel(origin.runtime),
        origin.seed !== undefined && origin.seed !== null && '种子 ' + origin.seed]),
      sample.note && html`<span class="note">${sample.note}</span>`],
    body: html`${pairs(sample.origin?.summary ?? [])}
      <audio controls preload="none" src="${sampleURL(id)}"></audio>
      ${sample.transcript ? html`<details><summary>逐字稿</summary><p>${sample.transcript}</p></details>` :
        html`<p class="hint">还没有逐字稿</p>`}`,
    actions: [clone && button('用于克隆', 'sample-clone', {id}),
      complete(origin) && button('另存为新语音', 'sample-voice', {id}), button('编辑', 'sample-edit', {id}),
      button('删除', 'sample-delete', {id, kind: 'danger'})],
  });
}

function filters() {
  const models = new Map();
  for (const sample of state.samples) {
    if (sample.origin?.model_id) models.set(sample.origin.model_id, sample.origin.model_name);
  }
  const all = [{value: '', label: '全部'}];
  return html`<div class="filters">
    ${select('source', '来源', all.concat(Object.entries(SOURCES).map(([value, label]) => ({value, label}))), filter.source)}
    ${models.size > 0 && select('model', '生成模型', all.concat([...models].map(([value, label]) => ({value, label}))),
      filter.model)}
  </div>`;
}

function render(root) {
  const shown = state.samples.filter(sample => (!filter.source || sample.source === filter.source) &&
    (!filter.model || sample.origin?.model_id === filter.model));
  const clone = state.models.some(model => model.params.some(param => param.kind === 'sample'));
  const actions = html`${button('录制样本', 'sample-record')}${button('上传样本', 'sample-upload', {kind: 'primary'})}`;
  root.innerHTML = String(html`${pageHead('样本库', actions)}${state.samples.length ? html`${filters()}${shown.length ?
    list(shown.map(sample => sampleItem(sample, clone))) : emptyCard('没有符合条件的样本')}` : emptyCard('还没有样本')}`);
  root.querySelectorAll('.filters select').forEach(element => element.addEventListener('change', () => {
    filter[element.name] = element.value;
    render(root);
  }));
}

// Try the sample as reference audio in the studio, with the first ready model that clones.
function cloneSample(sample) {
  const model = state.models.find(entry => isReady(entry) && entry.params.some(param => param.kind === 'sample'));
  if (!model) {
    notice('先在「模型」准备一个支持参考音克隆的模型，例如 Qwen3-TTS Base。', true);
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
    title: '录制样本',
    content: html`${sampleFields()}<div class="recorder"><button type="button" class="button" data-part="toggle">开始录制</button>
      <p class="hint" data-part="status" aria-live="polite"></p><audio controls hidden></audio></div>`,
    label: '保存',
    submit: data => {
      if (!recording) throw new Error('请先录制一段音频。');
      data.set('file', recording, 'recording.wav');
      data.set('source', 'recorded');
      return api('samples', 'POST', data).then(() => '已保存到样本库');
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
          recording = wav(buffer);
          if (url) URL.revokeObjectURL(url);
          url = URL.createObjectURL(recording);
          player.src = url;
          player.hidden = false;
          status.textContent = '录制完成';
        } catch (error) {
          status.textContent = error.message;
        } finally {
          if (context) await context.close().catch(() => {});
          if (active) {
            trigger.disabled = false;
            trigger.textContent = '重新录制';
            submitButton.disabled = !recording;
          }
        }
      };
      recorder.start();
      limit = setTimeout(() => { if (recorder.state === 'recording') recorder.stop(); }, 119000);
      trigger.disabled = false;
      trigger.textContent = '结束录制';
      status.textContent = '正在录制…';
    } catch (error) {
      stopTracks();
      status.textContent = error.message;
      trigger.disabled = false;
      submitButton.disabled = !recording;
    }
  });
}

export default {
  title: '样本库',
  icon: 'samples',
  render,
  actions: {
    'sample-record': recordSample,
    'sample-upload': () => openDialog({
      title: '上传样本',
      content: html`${sampleFields()}
        <label class="field"><span class="label">WAV 文件</span><input name="file" type="file" accept=".wav,audio/wav" required>
        <span class="hint">16 位 PCM WAV，8 至 96 kHz，0.25 至 120 秒</span></label>`,
      label: '上传',
      submit: data => api('samples', 'POST', data).then(() => '已保存到样本库'),
    }),
    'sample-edit': id => openDialog({
      title: '编辑样本',
      content: sampleFields(sampleOf(id)),
      submit: data => api('samples/' + id, 'PUT', sampleMetadata(data)).then(() => '已保存'),
    }),
    'sample-delete': id => confirmDelete({title: '删除样本', path: 'samples/' + id, done: '已删除样本',
      question: '删除样本「' + sampleOf(id).name + '」？'}),
    'sample-clone': id => cloneSample(sampleOf(id)),
    'sample-voice': id => saveAsVoice(sampleOf(id).origin, {name: sampleOf(id).name}),
  },
};
