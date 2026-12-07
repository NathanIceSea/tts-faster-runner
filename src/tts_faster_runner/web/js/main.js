// The shell: navigation, drawing the current page, actions on buttons and keeping the state fresh.

import {html, onRefresh, refresh, state} from './lib.js';
import {closeDialog, dialogOpen, emptyCard, icon, notice, pageHead} from './ui.js';
import voices from './pages/voices.js';
import studio from './pages/studio.js';
import samples from './pages/samples.js';
import models from './pages/models.js';
import runtime from './pages/runtime.js';
import status from './pages/status.js';

const PAGES = {voices, studio, samples, models, runtime, status};
const ACTIONS = Object.assign({
  copy: async value => {
    await navigator.clipboard.writeText(value);
    notice('已复制');
  },
}, ...Object.values(PAGES).map(page => page.actions ?? {}));

const root = document.querySelector('#page');
const nav = document.querySelector('#nav');
const connection = document.querySelector('#connection');

const current = () => Object.hasOwn(PAGES, location.hash.slice(1)) ? location.hash.slice(1) : 'voices';

// Theme: follow the system unless the user picked light or dark. The page head applies it before the first paint.
const THEMES = {system: '跟随系统', light: '浅色', dark: '深色'};
const themes = document.querySelector('#theme');
const systemDark = matchMedia('(prefers-color-scheme: dark)');

function applyTheme() {
  const choice = localStorage.getItem('tts-theme') ?? 'system';
  const dark = choice === 'dark' || (choice === 'system' && systemDark.matches);
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  themes.querySelectorAll('button').forEach(option => option.setAttribute('aria-pressed', String(option.value === choice)));
}

themes.innerHTML = String(html`${Object.entries(THEMES).map(([value, label]) =>
  html`<button type="button" value="${value}" title="${label}" aria-label="${label}">${icon(value)}</button>`)}`);
themes.addEventListener('click', event => {
  const option = event.target.closest('button');
  if (!option) return;
  if (option.value === 'system') localStorage.removeItem('tts-theme');
  else localStorage.setItem('tts-theme', option.value);
  applyTheme();
});
systemDark.addEventListener('change', applyTheme);
applyTheme();

nav.innerHTML = String(html`${Object.entries(PAGES).map(([name, page]) =>
  html`<a href="#${name}" data-page="${name}">${icon(page.icon)}<span>${page.title}</span></a>`)}`);

function draw() {
  const name = current();
  const page = PAGES[name];
  nav.querySelectorAll('a').forEach(link => {
    if (link.dataset.page === name) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  document.title = page.title + ' · TTS Faster Runner';
  if (!state) return;
  // A page draws from scratch when it is opened, and may update in place afterwards.
  if (root.dataset.page !== name) {
    root.dataset.page = name;
    root.replaceChildren();
    window.scrollTo(0, 0);
  }
  page.render(root);
}
onRefresh(draw);

document.addEventListener('click', async event => {
  const trigger = event.target.closest('button[data-action]');
  if (!trigger || trigger.disabled) return;
  try {
    await ACTIONS[trigger.dataset.action]?.(trigger.dataset.id);
  } catch (error) {
    notice(error.message, true);
  }
});

// Draw at once from what is known, then again with fresh state (API clients change it too).
window.addEventListener('hashchange', () => {
  closeDialog();
  draw();
  refresh().catch(error => notice(error.message, true));
});

function online(ok) {
  connection.textContent = ok ? '服务已连接' : '连接失败';
  connection.parentElement.classList.toggle('online', ok);
}

async function connect() {
  try {
    await refresh();
    online(true);
  } catch (error) {
    online(false);
    root.dataset.page = '';
    root.innerHTML = String(html`${pageHead(PAGES[current()].title)}${emptyCard('连接失败，正在重试')}`);
    setTimeout(connect, 3000);
  }
}
connect();

// While downloads or detection run, keep the state fresh and redraw the pages that show them.
setInterval(async () => {
  if (!state || document.hidden) return;
  const busy = state.models.some(model => model.status.state === 'downloading') || state.hardware.state === 'checking' ||
    Object.values(state.backends).some(backend => backend.state === 'checking');
  if (!busy) return;
  try {
    await refresh(false);
    online(true);
    if (!dialogOpen() && PAGES[current()].live) draw();
  } catch (error) {
    online(false);
  }
}, 1500);
