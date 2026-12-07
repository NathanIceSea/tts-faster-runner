// Shared core: HTML templating, the service state and plain formatting. Nothing here touches the page layout.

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

export async function api(path, method = 'GET', body) {
  const options = {method};
  if (body instanceof FormData) {
    options.body = body;
  } else if (body !== undefined) {
    options.headers = {'Content-Type': 'application/json'};
    options.body = JSON.stringify(body);
  }
  const response = await fetch('/admin/api/' + path, options);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error?.message || '请求失败，请重试。');
  }
  if (response.status === 204) return undefined;
  return (response.headers.get('content-type') || '').includes('json') ? response.json() : response.text();
}

export async function refresh(draw = true) {
  state = await api('state');
  if (draw) redraw();
}

export const byId = (list, id) => list.find(item => item.id === id);
export const modelOf = id => byId(state.models, id);
export const voiceOf = id => byId(state.voices, id);
export const sampleOf = id => byId(state.samples, id);
export const READY = ['downloaded', 'specified'];
export const isReady = model => Boolean(model) && READY.includes(model.status.state);
export const sampleURL = id => '/admin/api/samples/' + encodeURIComponent(id) + '/audio';
export const generationURL = id => '/admin/api/generations/' + encodeURIComponent(id) + '/audio';
export const go = page => { location.hash = page; };

// Names shown for stored values

export const SOURCES = {generated: '生成', recorded: '录制', uploaded: '上传'};
export const MODEL_STATES = {downloaded: '已下载', specified: '指定文件', downloading: '下载中', failed: '下载失败',
  missing: '文件失效', absent: '未就绪'};
export const BACKEND_STATES = {ready: '可用', checking: '检测中', unavailable: '不可用', missing: '缺失'};
export const tone = value => ({ready: 'ok', unavailable: 'bad', missing: 'bad'})[value] ?? 'warn';

export const deviceLabel = device => device.id === 'cpu' ? device.name : device.name + ' (' + device.id + ')';

// The device as its backend reports it, falling back to the stored id.
export function runtimeLabel(runtime) {
  const backend = state.backends[runtime.backend];
  const device = backend?.devices?.find(item => item.id === runtime.device);
  return [backend?.label ?? runtime.backend, device ? deviceLabel(device) : runtime.device].filter(Boolean).join(' · ');
}

// Formatting

export function size(bytes) {
  const mb = bytes / 1048576;
  if (mb >= 1024) return (mb / 1024).toFixed(1) + ' GB';
  return (mb >= 10 ? Math.round(mb) : mb.toFixed(1)) + ' MB';
}

export function seconds(value) {
  if (value < 60) return value.toFixed(1) + ' 秒';
  return Math.floor(value / 60) + ' 分 ' + String(Math.round(value % 60)).padStart(2, '0') + ' 秒';
}

export function time(iso) {
  const date = new Date(iso);
  const pad = number => String(number).padStart(2, '0');
  return (date.getMonth() + 1) + ' 月 ' + date.getDate() + ' 日 ' + pad(date.getHours()) + ':' + pad(date.getMinutes());
}

export const dirname = path => path.replace(/[\\/][^\\/]*$/, '');
