// 运行环境: inference backends, the frameworks under them, their libraries and the devices. Detected, never installed.
// Only what this computer can run is listed: a backend its cards do not support is left out with its framework
// and libraries.

import {t} from '../i18n.js';
import {api, backendState, deviceLabel, html, isReady, join, libraryState, offered, refresh, state, tone} from '../lib.js';
import {badge, button, chip, emptyCard, facts, installCommands, item, list, pageHead, section} from '../ui.js';

// Language labels come from the models, since each model names its own language values.
function languageName(backendId, value) {
  for (const model of state.models.filter(entry => entry.backends.includes(backendId))) {
    const option = model.params.find(param => param.key === 'language')?.options.find(entry => entry.value === value);
    if (option) return option.label;
  }
  return value;
}

const stateBadge = value => badge(backendState(value), tone(value));
const deviceOrder = (a, b) => (a.index ?? -1) - (b.index ?? -1);

// Add another backend's view of the same framework: the devices and cards it names, and its install commands.
function merge(framework, other) {
  const union = (one, two, key) => [...new Map([...(one ?? []), ...(two ?? [])].map(item => [item[key], item])).values()];
  framework.devices = union(framework.devices, other.devices, 'id').sort(deviceOrder);
  framework.install = union(framework.install, other.install, 'command');
  const reached = new Set(framework.devices.map(device => device.id));
  framework.unusable = union(framework.unusable, other.unusable, 'id').filter(card => !reached.has(card.id)).sort(deviceOrder);
  framework.unusable_reason ||= other.unusable_reason;
}
const libraryBadge = value => badge(libraryState(value), tone(value));

function render(root) {
  const backends = Object.entries(state.backends).filter(([id]) => offered(id));
  // Name the Python only when backends run in different ones.
  const several = new Set(backends.map(([, backend]) => backend.python).filter(Boolean)).size > 1;
  const python = backend => several && backend.python ? t('runtime.python', {python: backend.python}) : '';
  const sep = t('common.listSep');

  const backendItems = backends.map(([id, backend]) => {
    const models = state.models.filter(model => model.backends.includes(id));
    const framework = backend.framework;
    return item({
      title: backend.label,
      badges: stateBadge(backend.state),
      meta: [backend.version && t('runtime.version', {version: backend.version}),
        t('runtime.framework', {label: framework.label + (framework.build ? ' (' + framework.build + ')' : '')}),
        t('runtime.modelsReady', {total: models.length, ready: models.filter(isReady).length}),
        python(backend), backend.message],
      body: installCommands('backend:' + id, backend.install ? [{command: backend.install}] : []),
    });
  });

  const frameworks = new Map();
  const libraries = new Map();
  for (const [id, backend] of backends) {
    // Backends in one Python share its framework; what each may use of it adds up.
    const frameworkKey = backend.framework.id + '|' + backend.python;
    const shared = frameworks.get(frameworkKey);
    if (shared) merge(shared, backend.framework);
    else frameworks.set(frameworkKey, {...backend.framework, key: frameworkKey, backend, users: []});
    frameworks.get(frameworkKey).users.push(backend.label);
    for (const library of backend.libraries) {
      const key = library.id + '|' + backend.python;
      if (!libraries.has(key)) libraries.set(key, {...library, key, backend, users: []});
      libraries.get(key).users.push(html`${backend.label} ${library.languages.length ?
        library.languages.map(value => chip(languageName(id, value))) : chip(t('runtime.required'))}`);
    }
  }

  // Cards the backend's build supports but this framework install cannot reach, and the install commands the
  // service offers, each named by what it installs.
  const frameworkItems = [...frameworks.values()].map(framework => {
    const unusable = framework.unusable ?? [];
    const installs = framework.install ?? [];
    return item({
      title: framework.label,
      badges: stateBadge(framework.state),
      meta: [facts([framework.version && t('runtime.version', {version: framework.version}), framework.build]),
        framework.devices.length > 0 && t('runtime.availableDevices', {devices: framework.devices.map(deviceLabel).join(sep)}),
        unusable.length > 0 && t('runtime.unavailableDevices', {devices: unusable.map(deviceLabel).join(sep)}),
        unusable.length > 0 && framework.unusable_reason,
        join(framework.users, ', '), python(framework.backend), framework.message],
      body: installCommands('framework:' + framework.key, installs),
    });
  });

  const libraryItems = [...libraries.values()].map(library => item({
    title: library.label,
    badges: libraryBadge(library.state),
    meta: [library.version, join(library.users, ', '), python(library.backend),
      library.state === 'missing' && t('runtime.missingModules', {modules: library.missing.join(sep)})],
    body: library.state !== 'ready' && installCommands('library:' + library.key, library.install ? [{command: library.install}] : []),
  }));

  // Every entry is a real device: the CPU, and each NVIDIA card with its driver and CUDA version on the card's own
  // line. What was not found is said below the list, not listed as a device.
  const hardware = state.hardware;
  let devices;
  if (hardware.state === 'checking') {
    devices = emptyCard(t('runtime.checking'));
  } else {
    const gpus = hardware.gpus ?? [];
    const note = hardware.state === 'error' ? hardware.message : gpus.length ? '' : t('runtime.noGpu');
    devices = html`${list([
      item({title: 'CPU', meta: [facts([hardware.cpu?.name,
        hardware.cpu?.threads && t('runtime.threads', {count: hardware.cpu.threads})])]}),
      ...gpus.map(gpu => item({title: deviceLabel(gpu), meta: [facts([gpu.memory && t('runtime.vram', {gb: gpu.memory}),
        gpu.capability && t('runtime.capability', {value: gpu.capability}),
        gpu.driver && t('runtime.driver', {version: gpu.driver}), gpu.cuda && 'CUDA ' + gpu.cuda])]})),
    ])}${note && html`<p class="hint section-note">${note}</p>`}`;
  }

  root.innerHTML = String(html`${pageHead(t('page.runtime'), button(t('runtime.detect'), 'runtime-detect'))}
    ${section(t('runtime.backends'), list(backendItems))}
    ${section(t('runtime.frameworks'), list(frameworkItems))}
    ${section(t('runtime.libraries'), libraryItems.length ? list(libraryItems) :
      emptyCard(t(backends.some(([, b]) => b.state === 'checking') ? 'runtime.checking' : 'common.none')))}
    ${section(t('runtime.devices'), devices)}`);
}

export default {
  title: () => t('page.runtime'),
  icon: 'runtime',
  live: true,
  render,
  actions: {
    'runtime-detect': async () => {
      await api('backends/detect', 'POST');
      await refresh();
    },
  },
};
