// The shell: navigation, drawing the current page, actions on buttons and keeping the state fresh.

import {language, setLanguage, t} from './i18n.js';
import {html, onRefresh, refresh, state} from './lib.js';
import {read, write} from './store.js';
import {clearNotice, closeDialog, dialogOpen, emptyCard, icon, notice, pageHead, syncDialogLabels} from './ui.js';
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
    notice(t('common.copied'));
  },
}, ...Object.values(PAGES).map(page => page.actions ?? {}));

const root = document.querySelector('#page');
const nav = document.querySelector('#nav');
const connection = document.querySelector('#connection');

const current = () => Object.hasOwn(PAGES, location.hash.slice(1)) ? location.hash.slice(1) : 'voices';

// Theme and language, one button each beside the connection status. Both show the setting in use: the theme
// button steps through system, light and dark, the language button switches between Chinese and English.
// The page head applies the theme before the first paint.
const tools = document.querySelector('#tools');
const THEMES = ['auto', 'light', 'dark'];
const systemDark = matchMedia('(prefers-color-scheme: dark)');
const themeChoice = () => THEMES.includes(read('tts-theme')) ? read('tts-theme') : 'auto';

function applyTheme() {
  const choice = themeChoice();
  document.documentElement.dataset.theme = choice === 'dark' || (choice === 'auto' && systemDark.matches) ? 'dark' : 'light';
  drawTools();
}

function drawTools() {
  const choice = themeChoice();
  const theme = t('theme.' + choice);
  const current = t('language.current');
  tools.innerHTML = String(html`
    <button type="button" data-tool="theme" title="${theme}" aria-label="${theme}">${icon(choice)}</button>
    <button type="button" data-tool="language" title="${current}" aria-label="${current}">${language === 'zh' ? '中' : 'EN'}</button>`);
}

tools.addEventListener('click', event => {
  const tool = event.target.closest('button')?.dataset.tool;
  if (tool === 'theme') {
    const next = THEMES[(THEMES.indexOf(themeChoice()) + 1) % THEMES.length];
    write('tts-theme', next === 'auto' ? null : next);
    applyTheme();
  } else if (tool === 'language') {
    setLanguage(language === 'zh' ? 'en' : 'zh');
    redrawAll();
  }
});
systemDark.addEventListener('change', applyTheme);
applyTheme();

function drawNav() {
  nav.setAttribute('aria-label', t('nav.label'));
  nav.innerHTML = String(html`${Object.entries(PAGES).map(([name, page]) =>
    html`<a href="#${name}" data-page="${name}">${icon(page.icon)}<span>${page.title()}</span></a>`)}`);
}
drawNav();

// Connection: 'connecting', 'online' or 'offline'.
let connectionState = 'connecting';

function drawConnection() {
  const key = connectionState === 'online' ? 'connection.online' :
    connectionState === 'offline' ? 'connection.failed' : 'connection.connecting';
  connection.textContent = t(key);
  connection.parentElement.classList.toggle('online', connectionState === 'online');
}
drawConnection();

function drawOffline() {
  root.dataset.page = '';
  root.innerHTML = String(html`${pageHead(PAGES[current()].title())}${emptyCard(t('connection.retrying'))}`);
}

function online(ok, error = null) {
  // The service answers but no longer takes this browser's token (the token was replaced): load the page again,
  // and the service shows how to get in.
  if (error?.code === 'unauthorized') location.reload();
  connectionState = ok ? 'online' : 'offline';
  drawConnection();
}

// After a language change everything is drawn again from scratch, once the service has sent its text in that language.
async function redrawAll() {
  closeDialog();
  clearNotice();
  syncDialogLabels();
  drawNav();
  drawTools();
  drawConnection();
  try {
    await refresh(false);
  } catch {
    // Drawn below from what is known; the next check reconnects.
  }
  root.dataset.page = '';
  draw();
  if (!state && connectionState === 'offline') drawOffline();
}

function draw() {
  const name = current();
  const page = PAGES[name];
  nav.querySelectorAll('a').forEach(link => {
    if (link.dataset.page === name) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  document.title = page.title() + ' · TTS Faster Runner';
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
  refresh().then(() => online(true), error => {
    online(false, error);
    notice(error.message, true);
  });
});

// One check at a time, each scheduled when the last one ends: quickly while downloads or detection run (their
// pages show progress), slowly otherwise, only to notice when the service stops or comes back. A service that
// comes back may have restarted, so its state is fetched again in full.
const busy = () => state.models.some(model => model.status.state === 'downloading') || state.hardware.state === 'checking' ||
  Object.values(state.backends).some(backend => backend.state === 'checking');

async function check() {
  const wasOnline = connectionState === 'online';
  try {
    if (!state || !wasOnline) {
      await refresh();
    } else if (busy()) {
      await refresh(false);
      if (!dialogOpen() && PAGES[current()].live) draw();
    } else {
      const response = await fetch('/health');
      if (!response.ok) throw new Error(t('error.requestFailed'));
    }
    online(true);
  } catch (error) {
    online(false, error);
    if (!state) drawOffline();
  }
  setTimeout(check, connectionState !== 'online' ? 3000 : busy() ? 1500 : 10000);
}
draw();
check();
