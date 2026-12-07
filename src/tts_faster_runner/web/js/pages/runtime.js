// 运行环境: inference backends, the frameworks under them, their libraries and the devices. Detected, never installed.

import {BACKEND_STATES, api, deviceLabel, html, isReady, join, refresh, state, tone} from '../lib.js';
import {badge, button, chip, command, emptyCard, facts, help, item, list, pageHead, section} from '../ui.js';

// Language labels come from the models, since each model names its own language values.
function languageName(backendId, value) {
  for (const model of state.models.filter(entry => entry.backends.includes(backendId))) {
    const option = model.params.find(param => param.key === 'language')?.options.find(entry => entry.value === value);
    if (option) return option.label;
  }
  return value;
}

const stateBadge = value => badge(BACKEND_STATES[value], tone(value));
const libraryBadge = value => badge(value === 'ready' ? '已安装' : '缺失', tone(value));

function render(root) {
  const backends = Object.entries(state.backends);
  // Name the Python only when backends run in different ones.
  const several = new Set(backends.map(([, backend]) => backend.python).filter(Boolean)).size > 1;
  const python = backend => several && backend.python ? '运行于 ' + backend.python : '';

  const backendItems = backends.map(([id, backend]) => {
    const models = state.models.filter(model => model.backends.includes(id));
    const framework = backend.framework;
    return item({
      title: backend.label,
      badges: stateBadge(backend.state),
      meta: [backend.version && '版本 ' + backend.version,
        '运行框架：' + framework.label + (framework.build ? ' (' + framework.build + ')' : ''),
        '可运行 ' + models.length + ' 个模型，其中 ' + models.filter(isReady).length + ' 个已就绪',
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
        library.languages.map(value => chip(languageName(id, value))) : chip('必需')}`);
    }
  }

  const frameworkItems = [...frameworks.values()].map(framework => {
    // Graphics cards the machine has but this framework build cannot reach.
    const usable = new Set(framework.devices.map(device => device.id));
    const unusable = framework.state === 'ready' ? (state.hardware.gpus ?? []).filter(gpu => !usable.has(gpu.id)) : [];
    return item({
      title: framework.label,
      badges: stateBadge(framework.state),
      meta: [facts([framework.version && '版本 ' + framework.version, framework.build]),
        framework.devices.length > 0 && '可用设备：' + framework.devices.map(deviceLabel).join('、'),
        unusable.length > 0 && html`不可用设备：${unusable.map(deviceLabel).join('、')}${framework.unusable_help &&
          help(framework.unusable_help)}`,
        join(framework.users, ', '), python(framework.backend), framework.message],
    });
  });

  const libraryItems = [...libraries.values()].map(library => item({
    title: library.label,
    badges: libraryBadge(library.state),
    meta: [library.version, join(library.users, ', '), python(library.backend),
      library.state !== 'ready' && '缺少模块：' + library.missing.join('、')],
    body: library.state !== 'ready' && command(library.install),
  }));

  const hardware = state.hardware;
  let devices;
  if (hardware.state === 'checking') {
    devices = [item({title: '正在检测…'})];
  } else {
    devices = [item({title: 'CPU', meta: [facts([hardware.cpu?.name, hardware.cpu?.threads && hardware.cpu.threads + ' 线程'])]})];
    if (hardware.gpus?.length) {
      devices.push(...hardware.gpus.map(gpu => item({title: gpu.name,
        meta: [facts([gpu.id, gpu.memory && gpu.memory + ' GB 显存'])]})));
      devices.push(item({title: 'NVIDIA 驱动', meta: [facts([hardware.driver, hardware.cuda && '支持 CUDA ' + hardware.cuda])]}));
    } else {
      devices.push(item({title: '显卡', meta: ['没有检测到 NVIDIA 显卡']}));
    }
  }

  root.innerHTML = String(html`${pageHead('运行环境', button('重新检测', 'runtime-detect'))}
    ${section('推理后端', list(backendItems))}
    ${section('运行框架', list(frameworkItems))}
    ${section('依赖库', libraryItems.length ? list(libraryItems) : emptyCard('正在检测…'))}
    ${section('设备', list(devices))}`);
}

export default {
  title: '运行环境',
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
