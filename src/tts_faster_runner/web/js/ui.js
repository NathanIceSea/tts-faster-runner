// Page building blocks. Every page is assembled from these, so the same thing always looks the same.

import {t} from './i18n.js';
import {Html, api, attrs, html, join, refresh} from './lib.js';

// Icons: 24-unit strokes drawn in the current text colour.

const ICONS = {
  voices: 'M4 10v4M8 7v10M12 4v16M16 8v8M20 10v4',
  studio: 'M4 15v-3a8 8 0 0 1 16 0v3M4 15h2.5a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1zM20 15h-2.5a1 1 0 0 0-1 1v3a1 1 0 0 0 1 1H19a1 1 0 0 0 1-1z',
  samples: 'M9 17.5V6l10-2v11.5M9 17.5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0zM19 15.5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0z',
  models: 'M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9',
  runtime: 'M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4',
  status: 'M3 12h4l3-7 4 14 3-7h4',
  play: 'M8 5.5v13l10.5-6.5z',
  copy: 'M9 9h10v10H9zM5 15V5h10',
  light: 'M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7zM12 2.5v2M12 19.5v2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M2.5 12h2M19.5 12h2M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4',
  dark: 'M19.5 14.5A7.5 7.5 0 0 1 9.5 4.5a7.5 7.5 0 1 0 10 10z',
  auto: 'M4 5h16v11H4zM9 20h6M12 16v4',
};

export const icon = name => new Html('<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="' +
  ICONS[name] + '"/></svg>');

// Controls

// kind: '' | 'primary' | 'danger' | 'quiet'
export function button(label, action, {id = '', kind = '', small = false, disabled = false, glyph = '', title = ''} = {}) {
  const classes = ['button', kind, small && 'small', glyph && !label && 'icon-only'].filter(Boolean).join(' ');
  return html`<button type="button"${attrs({class: classes, 'data-action': action, 'data-id': id || null,
    disabled, title: title || null, 'aria-label': title || null})}>${glyph && icon(glyph)}${label}</button>`;
}

export const link = (label, page) => html`<a class="link" href="#${page}">${label}</a>`;
export const badge = (label, tone = '') => html`<span class="badge ${tone}">${label}</span>`;
export const chip = (label, tone = '') => html`<span class="chip ${tone}">${label}</span>`;
export const help = text => html`<span class="help" tabindex="0" title="${text}" aria-label="${text}">?</span>`;
export const copyButton = (value, title = t('common.copy')) => button('', 'copy', {id: value, small: true, glyph: 'copy', title});

// Layout

export function pageHead(title, actions = '') {
  return html`<header class="page-head"><h1>${title}</h1>${actions && html`<div class="actions">${actions}</div>`}</header>`;
}

export function section(title, content, actions = '') {
  return html`<section class="section"><div class="section-head"><h2>${title}</h2>
    ${actions && html`<div class="actions">${actions}</div>`}</div>${content}</section>`;
}

export const card = content => html`<div class="card">${content}</div>`;
export const emptyCard = (...lines) => html`<div class="card empty">${lines.map(line => html`<p>${line}</p>`)}</div>`;
export const list = items => items.length ? html`<div class="card list">${items}</div>` : emptyCard(t('common.none'));

// One entry of a list: title row with badges, meta lines beside the actions, then a full-width body.
export function item({title, badges = [], meta = [], body = '', actions = '', key = ''}) {
  const lines = meta.filter(line => line !== null && line !== undefined && line !== false && String(line) !== '');
  return html`<article class="item"${attrs({'data-key': key || null})}>
    <div class="item-title"><h3>${title}</h3>${badges}</div>
    ${actions && html`<div class="item-actions actions">${actions}</div>`}
    ${lines.length > 0 && html`<div class="item-meta">${lines.map(line => html`<p>${line}</p>`)}</div>`}
    ${body && html`<div class="item-body">${body}</div>`}
  </article>`;
}

// Separated facts on one line, such as "1.2 GB · 10 种语言".
export const facts = items => join(items, ' · ');

// Label-value pairs, such as the parameters a generation used.
export const pairs = items => items.length ?
  html`<dl class="pairs">${items.map(([label, value]) => html`<div><dt>${label}</dt><dd>${value}</dd></div>`)}</dl>` : '';

export const quote = content => html`<p class="quote">${content}</p>`;
export const command = text => html`<div class="command"><code>${text}</code>${copyButton(text)}</div>`;

// The clipboard API exists only on secure pages (HTTPS or this computer). A page opened over the network copies
// through a hidden text box instead, placed inside an open dialog because the dialog keeps the focus.
export async function copyText(text) {
  if (navigator.clipboard) return navigator.clipboard.writeText(text);
  const focused = document.activeElement;
  const box = document.createElement('textarea');
  box.value = text;
  box.readOnly = true;
  box.style.cssText = 'position: fixed; opacity: 0';
  (document.querySelector('dialog[open]') ?? document.body).append(box);
  box.select();
  const copied = document.execCommand('copy');
  box.remove();
  focused?.focus();
  if (!copied) throw new Error(t('common.copyFailed'));
}

// Install commands, folded under one "安装命令" toggle that stays open across redraws. An option may name what
// it installs.
const openInstalls = new Set();
document.addEventListener('toggle', event => {
  const key = event.target.dataset?.install;
  if (!key) return;
  if (event.target.open) openInstalls.add(key);
  else openInstalls.delete(key);
}, true);

export function installCommands(key, options) {
  if (!options.length) return '';
  return html`<details class="install"${attrs({'data-install': key, open: openInstalls.has(key)})}>
    <summary>${t('runtime.installCommands')}</summary>
    <div class="install-body">${options.map(option => html`${option.label &&
      html`<p class="install-label">${option.label}</p>`}${command(option.command)}`)}</div></details>`;
}

// Form fields

function field(label, control, {hint = ''} = {}) {
  return html`<label class="field"><span class="label">${label}</span>${control}${hint && html`<span class="hint">${hint}</span>`}</label>`;
}

// options: [{value, label, disabled}]
export function select(name, label, options, value, extra = {}) {
  const choices = options.length ? options : [{value: '', label: t('common.noOptions'), disabled: true}];
  return field(label, html`<select${attrs({name, ...extra})}>${choices.map(option => html`<option${attrs({
    value: option.value, selected: option.value === value, disabled: Boolean(option.disabled)})}>${option.label}</option>`)}</select>`);
}

export const input = (name, label, value = '', extra = {}) => field(label, html`<input${attrs({name, value, ...extra})}>`);

export const textarea = (name, label, value = '', extra = {}) =>
  field(label, html`<textarea${attrs({name, rows: 3, ...extra})}>${value}</textarea>`);

export const checkbox = (name, label, checked) =>
  html`<label class="check"><input type="checkbox"${attrs({name, checked: Boolean(checked)})}><span>${label}</span></label>`;

export const fieldset = (legend, content) => html`<fieldset><legend>${legend}</legend>${content}</fieldset>`;

// Toast

let noticeTimer;
export function notice(message, bad = false) {
  const node = document.querySelector('#notice');
  node.textContent = message;
  node.classList.toggle('bad', bad);
  node.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { node.hidden = true; }, 5000);
}

export function clearNotice() {
  clearTimeout(noticeTimer);
  document.querySelector('#notice').hidden = true;
}

// Dialog: one at a time. submit(data) returns the toast text, or false to keep the dialog open.

const dialog = document.querySelector('#dialog');
const form = document.querySelector('#dialog-form');
const body = document.querySelector('#dialog-body');
const closeButton = document.querySelector('#dialog-close');
const submitButton = document.querySelector('#dialog-submit');
const cancelButton = document.querySelector('#dialog-cancel');
const errorBox = document.querySelector('#dialog-error');
let current = null;

// Static dialog controls live in index.html; keep their text in step with the chosen language.
export function syncDialogLabels() {
  closeButton.setAttribute('aria-label', t('common.close'));
  cancelButton.textContent = t('common.cancel');
  if (!dialog.open) submitButton.textContent = t('common.save');
}
syncDialogLabels();

// Clearing the body also stops any audio in it.
function finish() {
  const closed = current;
  current = null;
  body.replaceChildren();
  closed?.onClose?.();
}

export function openDialog({title, content, submit = null, label = t('common.save'), wide = false, danger = false, onClose = null}) {
  if (dialog.open) {
    dialog.close();
    finish();
  }
  syncDialogLabels();
  document.querySelector('#dialog-title').textContent = title;
  body.innerHTML = String(content);
  errorBox.hidden = true;
  submitButton.textContent = submit ? label : t('common.close');
  submitButton.disabled = false;
  submitButton.classList.toggle('danger-fill', danger);
  cancelButton.hidden = !submit;
  dialog.classList.toggle('wide', wide);
  current = {submit, onClose};
  dialog.showModal();
  return {body, form, submitButton};
}

export const dialogOpen = () => dialog.open;
export const closeDialog = () => { if (dialog.open) dialog.close(); };

export function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

// A submission belongs to the dialog it came from. When that dialog has been closed or replaced by the time the
// request ends, the result no longer touches the dialog on screen.
form.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitButton.disabled) return;
  const mine = current;
  if (!mine?.submit) {
    dialog.close();
    return;
  }
  submitButton.disabled = true;
  errorBox.hidden = true;
  let message;
  try {
    message = await mine.submit(new FormData(form));
  } catch (error) {
    if (current === mine) showError(error.message);
    return;
  } finally {
    if (current === mine) submitButton.disabled = false;
  }
  if (message === false) return;
  if (current === mine) dialog.close();
  notice(message || t('common.saved'));
  // The action is done; a failed refresh afterwards is reported on its own.
  refresh().catch(error => notice(error.message, true));
});

// The close event arrives later; by then another dialog may already be open, and that one stays.
dialog.addEventListener('close', () => {
  if (!dialog.open) finish();
});
closeButton.addEventListener('click', () => dialog.close());
cancelButton.addEventListener('click', () => dialog.close());

// Confirm in the page's own dialog: embedded browsers may suppress window.confirm and answer "cancel".
export function confirmDelete({title, question, path, done, label = t('common.delete')}) {
  openDialog({title, content: html`<p class="confirm">${question}</p>`, label, danger: true, submit: async () => {
    await api(path, 'DELETE');
    return done;
  }});
}

// Keep the elements that are still listed, add the new ones and drop the rest, so playing audio is not interrupted.
export function syncChildren(container, entries, key, render) {
  const existing = new Map([...container.children].map(element => [element.dataset.key, element]));
  let previous = null;
  for (const entry of entries) {
    let element = existing.get(key(entry));
    existing.delete(key(entry));
    if (!element) {
      const holder = document.createElement('template');
      holder.innerHTML = String(render(entry)).trim();
      element = holder.content.firstElementChild;
    }
    const next = previous ? previous.nextElementSibling : container.firstElementChild;
    if (element !== next) container.insertBefore(element, next);
    previous = element;
  }
  existing.forEach(element => element.remove());
}
