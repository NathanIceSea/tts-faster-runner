// 语音: the saved voices clients call by ID.

import {t} from '../i18n.js';
import {go, html, modelOf, runtimeLabel, state, usable, voiceOf} from '../lib.js';
import {badge, button, confirmDelete, copyButton, emptyCard, facts, item, link, list, pageHead} from '../ui.js';
import {configOf, openVoiceDialog, paramsSummary} from '../voice.js';
import {useConfig} from './studio.js';

function voiceItem(voice) {
  const model = modelOf(voice.model_id);
  const id = voice.id;
  return item({
    title: voice.name,
    // Until detection finishes, whether a voice can run is not known yet; that is not a fault.
    badges: voice.checking ? badge(t('backendState.checking'), 'warn') : voice.problem && badge(t('voices.unavailable'), 'bad'),
    meta: [
      // A missing device is already explained by the voice's problem below.
      facts([model?.name ?? voice.model_id, runtimeLabel(voice.runtime, '')]),
      model && paramsSummary(model, voice.params),
      voice.problem && !voice.checking && html`<span class="text-bad">${voice.problem}</span>`,
      html`<span class="id-line"><code>${id}</code>${copyButton(id, t('common.copyId'))}</span>`,
    ],
    actions: [button(t('voices.try'), 'voice-try', {id}), button(t('common.edit'), 'voice-edit', {id}),
      button(t('voices.duplicate'), 'voice-copy', {id}), button(t('common.delete'), 'voice-delete', {id, kind: 'danger'})],
  });
}

function render(root) {
  const ready = state.models.some(usable);
  const content = state.voices.length ? list(state.voices.map(voiceItem)) :
    ready ? emptyCard(t('voices.empty')) : emptyCard(t('voices.noModels'), link(t('voices.goModels'), 'models'));
  root.innerHTML = String(html`${pageHead(t('page.voices'), button(t('voice.newTitle'), 'voice-new', {kind: 'primary', disabled: !ready}))}${content}`);
}

export default {
  title: () => t('page.voices'),
  icon: 'voices',
  live: true,
  render,
  actions: {
    'voice-new': () => openVoiceDialog(),
    'voice-edit': id => openVoiceDialog({voice: voiceOf(id)}),
    'voice-copy': id => openVoiceDialog({preset: {...configOf(voiceOf(id)), name: t('voices.copyName', {name: voiceOf(id).name})}}),
    'voice-try': id => {
      useConfig(configOf(voiceOf(id)), id);
      go('studio');
    },
    'voice-delete': id => confirmDelete({title: t('voices.deleteTitle'), path: 'voices/' + id, done: t('voices.deleted'),
      question: t('voices.deleteQuestion', {name: voiceOf(id).name})}),
  },
};
