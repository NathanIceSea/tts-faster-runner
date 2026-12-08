// 运行环境: inference backends, the frameworks under them, their libraries and the devices. Detected, never installed.

import {t} from '../i18n.js';
import {api, backendState, deviceLabel, html, isReady, join, libraryState, refresh, state, tone} from '../lib.js';
import {badge, button, chip, command, emptyCard, facts, help, item, list, pageHead, section} from '../ui.js';

// Language labels come from the models, since each model names its own language values.
function languageName(backendId, value) {
  for (const model of state.models.filter(entry => entry.backends.includes(backendId))) {
    const option = model.params.find(param => param.key === 'language')?.options.find(entry => entry.value === value);
    if (option) return option.label;
  }
  return value;
}

const stateBadge = value => badge(backendState(value), tone(value));
const libraryBadge = value => badge(libraryState(value), tone(value));

function render(root) {
  const backends = Object.entries(state.backends);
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
      body: backend.install && command(backend.install),
    });
  });

  const frameworks = new Map();
  const libraries = new Map();
  for (const [id, backend] of backends) {
    const frameworkKey = backend.framework.id + '|' + backend.python;
    if (!frameworks.has(frameworkKey)) frameworks.set(frameworkKey, {...backend.framework, backend, users: []});
    frameworks.get(frameworkKey).users.push(backend.label);
    for (const library of backend.libraries) {
      const key = library.id + '|' + backend.python;
      if (!libraries.has(key)) libraries.set(key, {...library, backend, users: []});
      libraries.get(key).users.push(html`${backend.label} ${library.languages.length ?
        library.languages.map(value => chip(languageName(id, value))) : chip(t('runtime.required'))}`);
    }
  }

  const frameworkItems = [...frameworks.values()].map(framework => {
    // Graphics cards the machine has but this framework build cannot reach.
    const usable = new Set(framework.devices.map(device => device.id));
    const unusable = framework.state === 'ready' ? (state.hardware.gpus ?? []).filter(gpu => !usable.has(gpu.id)) : [];
    const unusableHelp = framework.unusable_help;
    return item({
      title: framework.label,
      badges: stateBadge(framework.state),
      meta: [facts([framework.version && t('runtime.version', {version: framework.version}), framework.build]),
        framework.devices.length > 0 && t('runtime.availableDevices', {devices: framework.devices.map(deviceLabel).join(sep)}),
        unusable.length > 0 && html`${t('runtime.unavailableDevices', {devices: unusable.map(deviceLabel).join(sep)})}${unusableHelp &&
          help(unusableHelp)}`,
        join(framework.users, ', '), python(framework.backend), framework.message],
    });
  });

  const libraryItems = [...libraries.values()].map(library => item({
    title: library.label,
    badges: libraryBadge(library.state),
    meta: [library.version, join(library.users, ', '), python(library.backend),
      library.state !== 'ready' && t('runtime.missingModules', {modules: library.missing.join(sep)})],
    body: library.state !== 'ready' && command(library.install),
  }));

  const hardware = state.hardware;
  let devices;
  if (hardware.state === 'checking') {
    devices = [item({title: t('runtime.checking')})];
  } else {
    devices = [item({title: 'CPU', meta: [facts([hardware.cpu?.name,
      hardware.cpu?.threads && t('runtime.threads', {count: hardware.cpu.threads})])]})];
    if (hardware.gpus?.length) {
      devices.push(...hardware.gpus.map(gpu => item({title: gpu.name,
        meta: [facts([gpu.id, gpu.memory && t('runtime.vram', {gb: gpu.memory})])]})));
      devices.push(item({title: t('runtime.nvidiaDriver'),
        meta: [facts([hardware.driver, hardware.cuda && t('runtime.cudaSupport', {cuda: hardware.cuda})])]}));
    } else {
      devices.push(item({title: t('runtime.gpu'), meta: [t('runtime.noGpu')]}));
    }
  }

  root.innerHTML = String(html`${pageHead(t('page.runtime'), button(t('runtime.detect'), 'runtime-detect'))}
    ${section(t('runtime.backends'), list(backendItems))}
    ${section(t('runtime.frameworks'), list(frameworkItems))}
    ${section(t('runtime.libraries'), libraryItems.length ? list(libraryItems) : emptyCard(t('runtime.checking')))}
    ${section(t('runtime.devices'), list(devices))}`);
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
