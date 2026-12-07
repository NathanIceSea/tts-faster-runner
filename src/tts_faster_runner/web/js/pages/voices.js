// 语音: the saved voices clients call by ID.

import {go, html, isReady, modelOf, runtimeLabel, state, voiceOf} from '../lib.js';
import {badge, button, confirmDelete, copyButton, emptyCard, facts, item, link, list, pageHead} from '../ui.js';
import {configOf, openVoiceDialog, paramsSummary} from '../voice.js';
import {useConfig} from './studio.js';

function voiceItem(voice) {
  const model = modelOf(voice.model_id);
  const id = voice.id;
  return item({
    title: voice.name,
    badges: voice.problem && badge('不可用', 'bad'),
    meta: [
      facts([model?.name ?? voice.model_id, runtimeLabel(voice.runtime)]),
      model && paramsSummary(model, voice.params),
      voice.problem && html`<span class="text-bad">${voice.problem}</span>`,
      html`<span class="id-line"><code>${id}</code>${copyButton(id, '复制 ID')}</span>`,
    ],
    actions: [button('试听', 'voice-try', {id}), button('编辑', 'voice-edit', {id}), button('创建副本', 'voice-copy', {id}),
      button('删除', 'voice-delete', {id, kind: 'danger'})],
  });
}

function render(root) {
  const ready = state.models.some(isReady);
  const content = state.voices.length ? list(state.voices.map(voiceItem)) :
    ready ? emptyCard('还没有语音') : emptyCard('还没有可用的模型', link('前往「模型」', 'models'));
  root.innerHTML = String(html`${pageHead('语音', button('新建语音', 'voice-new', {kind: 'primary', disabled: !ready}))}${content}`);
}

export default {
  title: '语音',
  icon: 'voices',
  live: true,
  render,
  actions: {
    'voice-new': () => openVoiceDialog(),
    'voice-edit': id => openVoiceDialog({voice: voiceOf(id)}),
    'voice-copy': id => openVoiceDialog({preset: {...configOf(voiceOf(id)), name: voiceOf(id).name + ' 副本'}}),
    'voice-try': id => {
      useConfig(configOf(voiceOf(id)), id);
      go('studio');
    },
    'voice-delete': id => confirmDelete({title: '删除语音', path: 'voices/' + id, done: '已删除语音',
      question: '删除语音「' + voiceOf(id).name + '」？使用这个 ID 的客户端将无法再调用它。'}),
  },
};
