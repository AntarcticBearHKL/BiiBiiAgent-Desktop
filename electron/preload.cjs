'use strict';

const { contextBridge, ipcRenderer } = require('electron');

function on(channel, callback) {
  const listener = (_event, value) => callback(value);
  ipcRenderer.on(channel, listener);
  return () => ipcRenderer.removeListener(channel, listener);
}

contextBridge.exposeInMainWorld('biibiagent', {
  call: (method, params) => ipcRenderer.invoke('engine:call', method, params),
  engineStatus: () => ipcRenderer.invoke('engine:status'),
  info: () => ipcRenderer.invoke('app:info'),
  on,
  window: {
    minimize: () => ipcRenderer.invoke('window:minimize'),
    maximize: () => ipcRenderer.invoke('window:maximize'),
    isMaximized: () => ipcRenderer.invoke('window:isMaximized'),
    close: () => ipcRenderer.invoke('window:close'),
    hide: () => ipcRenderer.invoke('window:hide'),
    show: () => ipcRenderer.invoke('window:show'),
    quit: () => ipcRenderer.invoke('app:quit'),
    startDrag: () => ipcRenderer.invoke('window:start-drag'),
    beginDrag: () => ipcRenderer.invoke('window:begin-drag'),
    endDrag: () => ipcRenderer.invoke('window:end-drag'),
    beginResize: () => ipcRenderer.invoke('window:begin-resize'),
    endResize: () => ipcRenderer.invoke('window:end-resize'),
    fullscreen: (on) => ipcRenderer.invoke('window:fullscreen', on),
    isFullscreen: () => ipcRenderer.invoke('window:isFullscreen'),
    mini: (on) => ipcRenderer.invoke('player:mini', on),
  },
  shell: {
    open: (url) => ipcRenderer.invoke('shell:open', url),
    openPath: (path) => ipcRenderer.invoke('shell:openPath', path),
  },
  dialog: {
    error: (title, message) => ipcRenderer.invoke('dialog:error', title, message),
    pickFolder: (title) => ipcRenderer.invoke('dialog:pick-folder', title),
  },
  share: {
    open: (text) => ipcRenderer.invoke('share:open', text),
  },
  clip: {
    ready: () => ipcRenderer.invoke('clip:ready'),
    source: (playerId) => ipcRenderer.invoke('clip:source', playerId),
  },
  ai: {
    context: () => ipcRenderer.invoke('ai:context'),
    close: () => ipcRenderer.invoke('ai:close'),
    openVideo: (options) => ipcRenderer.invoke('ai:open-video', options),
    openPoster: (id) => ipcRenderer.invoke('ai:open-poster', id),
    onContext: (callback) => on('ai:context', callback),
  },
  player: {
    launch: (options, newWindow) => ipcRenderer.invoke('player:launch', options, !!newWindow),
    options: () => ipcRenderer.invoke('player:options'),
    nativeList: () => ipcRenderer.invoke('player:native-list'),
    open: (options) => ipcRenderer.invoke('player:open', options),
    rect: (rect) => ipcRenderer.invoke('player:rect', rect),
    visible: (visible) => ipcRenderer.invoke('player:visible', visible),
    command: (cmd, value) => ipcRenderer.invoke('player:command', cmd, value),
    commandFor: (playerId, cmd, value) => ipcRenderer.invoke('player:command-for', playerId, cmd, value),
    close: () => ipcRenderer.invoke('player:close'),
    detach: () => ipcRenderer.invoke('player:detach'),
    onState: (callback) => on('player:state', callback),
    onOpened: (callback) => on('player:opened', callback),
    onViewport: (callback) => on('player:viewport', callback),
    onRequestOpen: (callback) => on('player:request-open', callback),
    onClick: (callback) => on('player:click', callback),
    onDoubleClick: (callback) => on('player:doubleclick', callback),
    onMouseMove: (callback) => on('player:mousemove', callback),
    onDanmaku: (callback) => on('player:danmaku', callback),
    onLongPress: (callback) => on('player:longpress', callback),
  },
  telemetry: {
    device: (user) => ipcRenderer.invoke('telemetry:device', user),
    heartbeat: (user) => ipcRenderer.invoke('telemetry:heartbeat', user),
    crash: (payload) => ipcRenderer.send('telemetry:crash', payload),
  },
  update: {
    check: () => ipcRenderer.invoke('update:check'),
    download: () => ipcRenderer.invoke('update:download'),
    open: (url) => ipcRenderer.invoke('update:open', url),
    install: () => ipcRenderer.invoke('update:install'),
    prefs: () => ipcRenderer.invoke('update:get-prefs'),
    setPrefs: (patch) => ipcRenderer.invoke('update:set-prefs', patch),
    onResult: (callback) => on('update:result', callback),
    onProgress: (callback) => on('update:progress', callback),
    onReady: (callback) => on('update:ready', callback),
    onPrefs: (callback) => on('update:prefs', callback),
  },
  autostart: {
    set: (enabled) => ipcRenderer.invoke('autostart:set', enabled),
    get: () => ipcRenderer.invoke('autostart:get'),
  },
  tray: {
    balloon: (title, content) => ipcRenderer.invoke('tray:balloon', title, content),
  },
  app: {
    navigateMain: (route) => ipcRenderer.invoke('app:navigate-main', route),
    onNavigate: (callback) => on('app:navigate', callback),
    onOpenPoster: (callback) => on('app:open-poster', callback),
  },
  loginWeb: {
    cookies: () => ipcRenderer.invoke('login:web-cookies'),
    clear: () => ipcRenderer.invoke('login:web-clear'),
    warm: () => ipcRenderer.invoke('login:web-warm'),
    setTheme: (theme) => ipcRenderer.invoke('login:set-theme', theme),
  },
  updateResult: (callback) => on('update:result', callback),
  accountChanged: (callback) => on('account:changed', callback),
  settingsChanged: (callback) => on('settings:changed', callback),
  engineStatusChanged: (callback) => on('engine:status', callback),
  fish: {
    onHistory: (callback) => on('fish:history', callback),
  },
  provider: {
    summary: () => ipcRenderer.invoke('provider:summary'),
    openSettings: () => ipcRenderer.invoke('provider:open-settings'),
    onChanged: (callback) => on('provider:changed', callback),
  },
});

function sendTelemetryCrash(payload) {
  try {
    ipcRenderer.send('telemetry:crash', payload);
  } catch {
    /* telemetry must never recurse or break the renderer */
  }
}

try {
  window.addEventListener('error', (event) => {
    try {
      const error = event && event.error;
      const message = (error && (error.message || error.name))
        ? `${error.name || 'Error'}: ${error.message || ''}`
        : (event && event.message ? String(event.message) : 'Renderer error');
      const stack = error && error.stack ? String(error.stack) : message;
      sendTelemetryCrash({
        message,
        stack,
        extra: {
          process: 'renderer',
          source: 'window_error',
          filename: event && event.filename ? String(event.filename) : '',
          lineno: event && event.lineno != null ? Number(event.lineno) : 0,
          colno: event && event.colno != null ? Number(event.colno) : 0,
        },
      });
    } catch {
      /* ignore */
    }
  });
  window.addEventListener('unhandledrejection', (event) => {
    try {
      const reason = event ? event.reason : null;
      const message = reason && reason.message
        ? `${reason.name || 'Error'}: ${reason.message}`
        : String(reason == null ? 'Unhandled promise rejection' : reason);
      const stack = reason && reason.stack ? String(reason.stack) : message;
      sendTelemetryCrash({
        message,
        stack,
        extra: {
          process: 'renderer',
          source: 'unhandled_rejection',
        },
      });
    } catch {
      /* ignore */
    }
  });
} catch {
  /* ignore */
}
