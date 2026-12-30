'use strict';

/**
 * Independent device/crash telemetry for the bilibili-桌面端测试 group.
 * Only talks to the telemetry worker; never sends cookies, tokens, API keys,
 * chat content or private files. All network/report errors are swallowed and
 * written to a local log only.
 */

const crypto = require('crypto');
const fs = require('fs');
const http = require('http');
const https = require('https');
const os = require('os');
const path = require('path');
const { app, screen } = require('electron');

const BASE = 'https://midtran.antarcticbearhkl.workers.dev';
const GROUP_CODE = 'TG-GVNQ-UDQ5';
const MAX_BODY_BYTES = 512 * 1024;
const MAX_STACK_BYTES = 64 * 1024;
const MAX_EXTRA_BYTES = 128 * 1024;
const TIMEOUT_MS = 5000;

let cachedDeviceId = '';
let lastUser = '';
let crashHandling = false;

function userDataPath(name) {
  return path.join(app.getPath('userData'), name);
}

function logLocal(message) {
  try {
    const dir = path.join(app.getPath('userData'), 'logs');
    fs.mkdirSync(dir, { recursive: true });
    const line = `${new Date().toISOString()} ${String(message || '').slice(0, 1000)}\n`;
    fs.appendFileSync(path.join(dir, 'telemetry.log'), line, 'utf8');
  } catch {
    /* local logging must never throw */
  }
}

function deviceId() {
  if (cachedDeviceId) return cachedDeviceId;
  try {
    const file = userDataPath('telemetry-device-id.txt');
    try {
      const existing = fs.readFileSync(file, 'utf8').trim();
      if (existing.length >= 8 && existing.length <= 128) {
        cachedDeviceId = existing;
        return cachedDeviceId;
      }
    } catch {
      /* first run */
    }
    const created = crypto.randomUUID();
    try {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      const tmp = `${file}.tmp`;
      fs.writeFileSync(tmp, created, 'utf8');
      fs.renameSync(tmp, file);
    } catch {
      /* keep the in-memory id for this session */
    }
    cachedDeviceId = created;
    return cachedDeviceId;
  } catch {
    if (!cachedDeviceId) cachedDeviceId = crypto.randomUUID();
    return cachedDeviceId;
  }
}

function clip(value, maxChars) {
  const text = value == null ? '' : String(value);
  return text.length <= maxChars ? text : text.slice(0, maxChars);
}

function clipUtf8(value, maxBytes) {
  const text = value == null ? '' : String(value);
  const buffer = Buffer.from(text, 'utf8');
  if (buffer.length <= maxBytes) return text;
  let end = maxBytes;
  while (end > 0 && (buffer[end] & 0xc0) === 0x80) end -= 1;
  return buffer.subarray(0, end).toString('utf8');
}

function platformName() {
  if (process.platform === 'win32') return 'windows';
  if (process.platform === 'darwin') return 'macos';
  if (process.platform === 'linux') return 'linux';
  return process.platform || 'unknown';
}

function archName() {
  const raw = process.arch || '';
  if (raw === 'x64') return 'x64';
  if (raw === 'arm64') return 'arm64';
  if (raw === 'ia32') return 'x86';
  return raw;
}

function osVersion() {
  try {
    if (typeof os.version === 'function') return clip(os.version(), 160);
  } catch {
    /* fall through */
  }
  return clip(`${os.type()} ${os.release()}`, 160);
}

function buildExtra() {
  const extra = {};
  try {
    const cpus = os.cpus() || [];
    if (cpus.length > 0 && cpus[0] && cpus[0].model) extra.cpu = clip(cpus[0].model.trim(), 120);
    extra.cpu_cores = cpus.length;
  } catch {
    /* ignore */
  }
  try {
    extra.memory_gb = Math.round((os.totalmem() / 1073741824) * 10) / 10;
  } catch {
    /* ignore */
  }
  try {
    const display = screen.getPrimaryDisplay();
    const size = display && display.size;
    if (size && size.width > 0 && size.height > 0) {
      extra.screen = `${Math.round(size.width)}x${Math.round(size.height)}`;
    }
    if (display && Number(display.scaleFactor) > 0) extra.scale_factor = display.scaleFactor;
  } catch {
    /* screen may be unavailable very early */
  }
  try {
    extra.electron = process.versions.electron || '';
    extra.chrome = process.versions.chrome || '';
  } catch {
    /* ignore */
  }
  return compactExtra(extra);
}

function compactExtra(extra) {
  const out = {};
  if (!extra || typeof extra !== 'object' || Array.isArray(extra)) return out;
  for (const [key, value] of Object.entries(extra)) {
    if (!/^[A-Za-z0-9_.-]{1,48}$/.test(key)) continue;
    if (value === undefined || value === null) continue;
    if (typeof value === 'string') out[key] = clipUtf8(value, 2000);
    else if (typeof value === 'number' && Number.isFinite(value)) out[key] = value;
    else if (typeof value === 'boolean') out[key] = value;
    else if (Array.isArray(value)) {
      out[key] = value.slice(0, 20).map((item) => (typeof item === 'number' && Number.isFinite(item) ? item : clipUtf8(item, 200)));
    }
  }
  return ensureExtraLimit(out);
}

function ensureExtraLimit(extra) {
  try {
    let encoded = Buffer.byteLength(JSON.stringify(extra), 'utf8');
    if (encoded <= MAX_EXTRA_BYTES) return extra;
    // Drop progressively less important fields if a caller passed huge context.
    const trimmed = { ...extra };
    for (const key of Object.keys(trimmed)) {
      if (encoded <= MAX_EXTRA_BYTES) break;
      delete trimmed[key];
      encoded = Buffer.byteLength(JSON.stringify(trimmed), 'utf8');
    }
    return trimmed;
  } catch {
    return {};
  }
}

function deviceFields(user) {
  const fields = {
    group_code: GROUP_CODE,
    device_id: deviceId(),
    app_version: app.getVersion ? app.getVersion() : '',
    platform: platformName(),
    os_version: osVersion(),
    arch: archName(),
    device_name: clip(os.hostname(), 120),
    locale: app.getLocale ? app.getLocale() : '',
    timezone: (() => {
      try {
        return Intl.DateTimeFormat().resolvedOptions().timeZone || '';
      } catch {
        return '';
      }
    })(),
    extra: buildExtra(),
  };
  const name = user == null ? '' : String(user).trim();
  if (name) fields.user = clip(name, 200);
  return fields;
}

function postJson(pathname, payload, timeoutMs = TIMEOUT_MS) {
  return new Promise((resolve) => {
    try {
      const body = Buffer.from(JSON.stringify(payload), 'utf8');
      if (body.length > MAX_BODY_BYTES) {
        resolve(false);
        return;
      }
      const url = new URL(BASE + pathname);
      const client = url.protocol === 'http:' ? http : https;
      const req = client.request(
        {
          protocol: url.protocol,
          hostname: url.hostname,
          port: url.port || undefined,
          path: `${url.pathname}${url.search}`,
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Accept: 'application/json',
            'Content-Length': body.length,
            'User-Agent': `BiiBiiAgent-Desktop/${app.getVersion ? app.getVersion() : ''}`,
          },
          timeout: timeoutMs,
        },
        (res) => {
          res.resume();
          const status = Number(res.statusCode) || 0;
          res.on('end', () => resolve(status >= 200 && status < 300));
          res.on('error', () => resolve(false));
        },
      );
      req.on('timeout', () => {
        try {
          req.destroy(new Error('timeout'));
        } catch {
          /* ignore */
        }
        resolve(false);
      });
      req.on('error', () => resolve(false));
      req.end(body);
    } catch {
      resolve(false);
    }
  });
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function postWithOneRetry(pathname, payload) {
  try {
    let ok = await postJson(pathname, payload);
    if (!ok) {
      await delay(700);
      ok = await postJson(pathname, payload);
    }
    if (!ok) logLocal(`${pathname} report failed`);
    return ok;
  } catch (error) {
    logLocal(`${pathname} report error: ${error && error.message ? error.message : error}`);
    return false;
  }
}

function reportDevice(user) {
  try {
    const raw = user == null ? '' : String(user);
    if (raw) lastUser = clip(raw, 200);
    const payload = deviceFields(raw || lastUser);
    void postWithOneRetry('/telemetry/v1/device', payload).catch(() => {});
    return true;
  } catch (error) {
    logLocal(`device payload error: ${error && error.message ? error.message : error}`);
    return false;
  }
}

function reportHeartbeat(user) {
  try {
    const raw = user == null ? '' : String(user);
    if (raw) lastUser = clip(raw, 200);
    const payload = deviceFields(raw || lastUser);
    if (!payload.user) return false;
    void postWithOneRetry('/telemetry/v1/heartbeat', payload).catch(() => {});
    return true;
  } catch (error) {
    logLocal(`heartbeat payload error: ${error && error.message ? error.message : error}`);
    return false;
  }
}

function normalizeCrash(input) {
  if (input instanceof Error) {
    return {
      message: `${input.name || 'Error'}: ${input.message || ''}`.trim(),
      stack: String(input.stack || `${input.name || 'Error'}: ${input.message || ''}`),
      extra: {},
    };
  }
  if (input && typeof input === 'object') {
    const err = input.error instanceof Error
      ? input.error
      : (input.reason instanceof Error ? input.reason : null);
    const message = input.message != null
      ? String(input.message)
      : (err ? `${err.name || 'Error'}: ${err.message || ''}`.trim()
        : (input.reason != null ? String(input.reason) : 'Unknown error'));
    const stack = input.stack != null
      ? String(input.stack)
      : (err ? String(err.stack || '') : (input.reason && input.reason.stack ? String(input.reason.stack) : ''));
    return {
      message: clip(message, 2000),
      stack: stack || message,
      extra: input.extra && typeof input.extra === 'object' ? input.extra : {},
    };
  }
  return { message: clip(String(input == null ? 'Unknown error' : input), 2000), stack: String(input == null ? '' : input), extra: {} };
}

function reportCrash(input, extraOverride) {
  try {
    const crash = normalizeCrash(input);
    const extra = compactExtra({ ...(crash.extra || {}), ...(extraOverride || {}) });
    const payload = deviceFields(lastUser);
    payload.occurred_at = new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
    payload.message = clip(crash.message || 'Unknown error', 2000);
    payload.stack = clipUtf8(crash.stack || payload.message, MAX_STACK_BYTES);
    payload.extra = ensureExtraLimit(extra);
    return postWithOneRetry('/telemetry/v1/crash', payload).catch(() => false);
  } catch (error) {
    logLocal(`crash payload error: ${error && error.message ? error.message : error}`);
    return Promise.resolve(false);
  }
}

function installMainHandlers() {
  try {
    process.on('uncaughtException', (error) => {
      if (crashHandling) return;
      crashHandling = true;
      try {
        const pending = reportCrash(error, { process: 'main', thread: 'main', source: 'uncaught_exception' });
        Promise.race([pending, delay(6000)]).finally(() => {
          try {
            app.exit(1);
          } catch {
            process.exit(1);
          }
        });
      } catch {
        try {
          app.exit(1);
        } catch {
          process.exit(1);
        }
      }
    });
    process.on('unhandledRejection', (reason) => {
      try {
        void reportCrash(reason, { process: 'main', thread: 'main', source: 'unhandled_rejection' });
      } catch {
        /* never recurse */
      }
    });
    app.on('render-process-gone', (_event, _webContents, details) => {
      try {
        const reason = details && details.reason ? String(details.reason) : 'unknown';
        if (reason === 'clean-exit') return;
        void reportCrash({
          message: `Renderer process gone: ${reason}`,
          stack: `render-process-gone reason=${reason} exitCode=${details && details.exitCode != null ? details.exitCode : ''}`,
          extra: {
            process: 'renderer',
            source: 'render-process-gone',
            reason,
            exit_code: details && details.exitCode != null ? details.exitCode : '',
          },
        });
      } catch {
        /* ignore */
      }
    });
    app.on('child-process-gone', (_event, details) => {
      try {
        const reason = details && details.reason ? String(details.reason) : 'unknown';
        if (reason === 'clean-exit') return;
        const type = details && details.type ? String(details.type) : 'child';
        const service = details && details.serviceName ? String(details.serviceName) : '';
        const name = details && details.name ? String(details.name) : '';
        void reportCrash({
          message: `Child process gone: ${type}${service ? `/${service}` : ''} (${reason})`,
          stack: `child-process-gone type=${type} service=${service} name=${name} reason=${reason} exitCode=${details && details.exitCode != null ? details.exitCode : ''}`,
          extra: {
            process: 'child',
            source: 'child-process-gone',
            child_type: type,
            service,
            name,
            reason,
            exit_code: details && details.exitCode != null ? details.exitCode : '',
          },
        });
      } catch {
        /* ignore */
      }
    });
  } catch (error) {
    logLocal(`install handlers error: ${error && error.message ? error.message : error}`);
  }
}

module.exports = {
  GROUP_CODE,
  deviceId,
  reportDevice,
  reportHeartbeat,
  reportCrash,
  installMainHandlers,
  logLocal,
};
