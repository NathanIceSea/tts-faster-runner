// Shared core: HTML templating, the service state and plain formatting. Nothing here touches the page layout.

import {language, t, tOr} from './i18n.js';

// HTML templating. Interpolated values are escaped unless they are already Html; arrays are joined;
// null, undefined and booleans render as nothing, so `${condition && html`…`}` works.

export class Html {
  constructor(text) { this.text = text; }
  toString() { return this.text; }
}

const ESCAPES = {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'};
export const esc = value => String(value ?? '').replace(/[&<>"']/g, letter => ESCAPES[letter]);

function text(value) {
  if (value instanceof Html) return value.text;
  if (Array.isArray(value)) return value.map(text).join('');
  if (value === null || value === undefined || typeof value === 'boolean') return '';
  return esc(value);
}

export function html(strings, ...values) {
  return new Html(strings.reduce((out, part, index) => out + text(values[index - 1]) + part));
}

// Join the non-empty items with a separator.
export const join = (items, separator) =>
  new Html(items.map(text).filter(Boolean).join(text(separator)));

// Attributes from an object: true renders the bare name, false and null leave it out.
export const attrs = values => new Html(Object.entries(values).map(([name, value]) =>
  value === true ? ' ' + name : value === false || value === null || value === undefined ? '' :
    ' ' + name + '="' + esc(value) + '"').join(''));

// Service state

export let state = null;
let redraw = () => {};
export const onRefresh = callback => { redraw = callback; };
export const rerender = () => redraw();

// The service words its messages and catalog names in the language each request asks for.
export async function api(path, method = 'GET', body) {
  const options = {method, headers: {'Accept-Language': language}};
  if (body instanceof FormData) {
    options.body = body;
  } else if (body !== undefined) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch('/admin/api/' + path, options);
  } catch {
    // The browser's own wording ("Failed to fetch") is neither in the page's language nor about the cause.
    throw new Error(t('connection.unreachable'));
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    const error = new Error(payload.error?.message || t('error.requestFailed'));
    error.code = payload.error?.code;
    throw error;
  }
  if (response.status === 204) return undefined;
  return (response.headers.get('content-type') || '').includes('json') ? response.json() : response.text();
}

// Refreshes may overlap (polling, page changes, actions); a response older than one already applied is dropped.
let asked = 0;
let applied = 0;

export async function refresh(draw = true) {
  const ticket = ++asked;
  const next = await api('state');
  if (ticket < applied) return;
  applied = ticket;
  state = next;
  if (draw) redraw();
}

export const byId = (list, id) => list.find(item => item.id === id);
export const modelOf = id => byId(state.models, id);
export const voiceOf = id => byId(state.voices, id);
export const sampleOf = id => byId(state.samples, id);
export const READY = ['downloaded', 'specified'];
export const isReady = model => Boolean(model) && READY.includes(model.status.state);
// Backends this computer can run. The others are left out of every list; voices that use one say so.
export const offered = id => Boolean(state.backends[id]) && state.backends[id].state !== 'unsupported';
// A model that is ready and that this computer can run with one of its backends.
export const usable = model => isReady(model) && model.backends.some(offered);
export const sampleURL = id => '/admin/api/samples/' + encodeURIComponent(id) + '/audio';
export const generationURL = id => '/admin/api/generations/' + encodeURIComponent(id) + '/audio';
export const go = page => { location.hash = page; };

// Names shown for stored values

export const SOURCE_KEYS = ['generated', 'recorded', 'uploaded'];
export const sourceLabel = value => tOr('source.' + value, value);
export const modelState = value => tOr('modelState.' + value, value);
export const backendState = value => tOr('backendState.' + value, value);
export const libraryState = value => t('libraryState.' + value);
export const tone = value => ({ready: 'ok', unavailable: 'bad', missing: 'bad', unsupported: 'bad', incompatible: 'bad', failed: 'bad', error: 'bad'})[value] ?? 'warn';

export const deviceLabel = device => device.id === 'cpu' ? device.name : device.name + ' (GPU ' + device.index + ')';
export const physicalDevice = id => id === 'cpu' ? {id, name: 'CPU'} : byId(state.hardware.gpus ?? [], id);

export function deviceName(id) {
  const device = physicalDevice(id);
  if (device) return deviceLabel(device);
  return state.hardware.state === 'ready' ? null : backendState(state.hardware.state);
}

export function runtimeLabel(runtime, missing = t('voice.deviceMissing')) {
  const backend = state.backends[runtime.backend];
  return [backend?.label ?? runtime.backend, deviceName(runtime.device) ?? missing].filter(Boolean).join(' · ');
}

// Formatting

export function size(bytes) {
  const mb = bytes / 1048576;
  if (mb >= 1024) return (mb / 1024).toFixed(1) + ' GB';
  return (mb >= 10 ? Math.round(mb) : mb.toFixed(1)) + ' MB';
}

export function seconds(value) {
  if (language === 'zh') {
    if (value < 60) return value.toFixed(1) + ' 秒';
    return Math.floor(value / 60) + ' 分 ' + String(Math.round(value % 60)).padStart(2, '0') + ' 秒';
  }
  if (value < 60) return value.toFixed(1) + ' s';
  return Math.floor(value / 60) + ' min ' + String(Math.round(value % 60)).padStart(2, '0') + ' s';
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export function time(iso) {
  const date = new Date(iso);
  const pad = number => String(number).padStart(2, '0');
  const clock = pad(date.getHours()) + ':' + pad(date.getMinutes());
  if (language === 'zh') return (date.getMonth() + 1) + ' 月 ' + date.getDate() + ' 日 ' + clock;
  return MONTHS[date.getMonth()] + ' ' + date.getDate() + ', ' + clock;
}

export const dirname = path => path.replace(/[\\/][^\\/]*$/, '');
