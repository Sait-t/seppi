#!/usr/bin/env node
// Seppi — interactive launcher for the local Seppia inference server.
//
//   seppi          pick model/drafter/context/host/key, start the server,
//                  then choose which coding agent to hand it to (default: copilot)
//   seppi start    just start the server with the last-used (remembered) setup
//   seppi serve    start only the server — no agent, no settings review
//   seppi stop     stop the running server
//   seppi status   is it running? on what port?
//   seppi config   open the settings picker
//   seppi ai       pick and launch a coding agent (no server changes)
//   seppi models   list detected models
//   seppi key      manage the API key
//   seppi logs     tail the server log
//   seppi --help   show help
//   seppi -v       print the version
//
// Dependencies: none (Node >= 20 only).

import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import http from 'node:http';
import { spawn, spawnSync } from 'node:child_process';
import readline from 'node:readline';

const IS_WIN = process.platform === 'win32';
// Shown by `seppi -v`. build-exe.mjs injects PKG_VERSION (from package.json)
// at bundle time, so the exe can never drift from package.json.
const VERSION = typeof PKG_VERSION !== 'undefined' ? PKG_VERSION : '1.7.6';
let DRY_RUN = false;
// Non-persistent context override for this process only (VRAM-fallback path).
// 0 = use config.contextSize. Never written to config.json.
let activeCtx = 0;
const CONFIG_DIR = process.env.SEPPPI_HOME
  ? path.resolve(process.env.SEPPPI_HOME)
  : path.join(os.homedir(), '.seppi');
const CONFIG_FILE = path.join(CONFIG_DIR, 'config.json');
const LOG_FILE = path.join(CONFIG_DIR, 'server.log');

const CTX_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304];
const CTX_LABELS = ['4K', '8K', '16K', '32K', '64K', '128K', '256K', '512K', '1M', '2M', '4M'];

// Context is a preference, not a command: the user picks the size they want
// and the server fits it to whatever VRAM is actually free at startup.
// n > 0 emits `auto:n` (fit down, capped at n); 0 emits plain `auto` (fit only).
function ctxSpec(n) {
  return n > 0 ? `auto:${n}` : 'auto';
}
const DRAFTERS = ['mtp', 'dflash2', 'auto', 'none', 'dspark', 'suffix', 'hybrid'];

const AGENTS = [
  { name: 'copilot', desc: 'GitHub Copilot CLI' },
  { name: 'claude', desc: 'Claude Code' },
  { name: 'codex', desc: 'OpenAI Codex CLI' },
  { name: 'chatgpt', desc: 'ChatGPT CLI' },
  { name: 'gemini', desc: 'Google Gemini CLI' },
  { name: 'opencode', desc: 'OpenCode' },
  { name: 'openclaw', desc: 'OpenClaw' },
  { name: 'cursor-agent', desc: 'Cursor CLI' },
  { name: 'qwen', desc: 'Qwen Code' },
  { name: 'dsh', desc: 'DeepSeek Harness' },
  { name: 'amp', desc: 'Amp (Sourcegraph)' },
  { name: 'droid', desc: 'Factory Droid' },
  { name: 'aider', desc: 'Aider' },
  { name: 'goose', desc: 'Goose (Block)' },
  { name: 'crush', desc: 'Crush (Charm)' },
  { name: 'iflow', desc: 'iFlow' },
];

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

const DEFAULTS = {
  modelPath: '',
  modelFolders: [],
  drafter: 'mtp',
  // Explicit drafter weights folder (e.g. --drafter-path). '' = auto-discover.
  drafterPath: '',
  contextSize: 1048576,
  host: '',
  hosts: ['127.0.0.1', '0.0.0.0'],
  port: 8003,
  quant: 'kv=seal2',
  embedHost: true,
  // Wire format Copilot uses for this server (chatLanguageModels.json).
  apiType: 'chat-completions',
  // 0 = don't pass --thinking-answer-reserve; '' = don't pass --thinking-loop-guard.
  thinkingReserve: 0,
  thinkingGuard: '',
  // Vision: mode ('' = server default, else auto|on|off|resident|dynamic) and
  // an optional mmproj weights file passed as --vision-path. The two are
  // separate on purpose: picking a mode must never discard the weights path.
  vision: '',
  visionPath: '',
  vramBudget: '',
  // Host-RAM KV parking budget (--kv-host-budget). '' = off (fast path);
  // 'auto' or a size like '8gb' lets the KV cache exceed VRAM over PCIe.
  kvHostBudget: '',
  // NVMe KV parking (--kv-disk). Warmup parks the warm prefix on disk, so
  // this must be on: 'auto' uses the default dir (~/.cache/seppia/kv);
  // '' = off, which makes warmup's park step fail.
  kvDisk: 'auto',
  // Tokens per prefill chunk (--prefill-chunk). A single image must fit in one
  // chunk; the server default (2048) is below the --image-max-tokens gate
  // (4096), so bigger screenshots die in plan::validate. 0 = omit (server default).
  prefillChunk: 4096,
  // Park a warm prefix on NVMe after the server is up (seppia warmup).
  warmup: true,
  // LoRA: loraDir is scanned for adapters; loraAdapters lists explicit paths
  // (each may carry a :scale suffix, e.g. C:\models\adapters\mylora.gguf:0.8).
  loraDir: '',
  loraAdapters: [],
  extraArgs: '',
  apiKeyPath: path.join(CONFIG_DIR, 'api.key'),
  lastCli: 'copilot',
  killServerOnExit: true,
};

const VISION_MODES = new Set(['', 'auto', 'on', 'off', 'resident', 'dynamic']);

let config = { ...DEFAULTS };

function loadConfig() {
  try {
    const raw = JSON.parse(fs.readFileSync(CONFIG_FILE, 'utf8'));
    config = { ...DEFAULTS, ...raw };
    if (!config.apiKeyPath) config.apiKeyPath = DEFAULTS.apiKeyPath;
    // <= 1.7.3 stored the vision mode and the mmproj path in one field, so
    // picking a mode wiped the path (and vice versa). Split them apart.
    if (config.vision && !VISION_MODES.has(config.vision)) {
      config.visionPath = config.visionPath || config.vision;
      config.vision = '';
    }
  } catch { /* first run: use defaults */ }
}

function saveConfig() {
  fs.mkdirSync(CONFIG_DIR, { recursive: true });
  fs.writeFileSync(CONFIG_FILE, JSON.stringify(config, null, 2));
}

function expand(p) {
  if (!p) return p;
  if (p === '~') return os.homedir();
  if (p.startsWith('~/') || p.startsWith('~\\')) return path.join(os.homedir(), p.slice(2));
  return p;
}

// ---------------------------------------------------------------------------
// Terminal helpers & interactive picker
// ---------------------------------------------------------------------------

const isTTY = process.stdin.isTTY && process.stdout.isTTY;
const color = (c, s) => (isTTY ? `\x1b[${c}m${s}\x1b[0m` : s);
const bold = (s) => color('1', s);
const cyan = (s) => color('36', s);
const dim = (s) => color('2', s);
const green = (s) => color('32', s);
const yellow = (s) => color('33', s);

function clearLine() { if (isTTY) process.stdout.write('\r\x1b[2K'); }

// readline assembles multi-byte escape sequences (Windows can split arrow-key
// sequences across data events) and delivers one whole key at a time.
let keypressWired = false;
function ensureKeypress() {
  if (!keypressWired) { readline.emitKeypressEvents(process.stdin); keypressWired = true; }
}

// Generic list picker: arrows move, typing filters, Tab/Enter = accept,
// Esc clears the filter, Ctrl-C cancels (returns undefined).
async function pick(title, items, opts = {}) {
  if (!isTTY) {
    // Non-interactive fallback: pick by index (env) or the first item.
    const i = Number(process.env.SEPPY_PICK);
    return items[Number.isFinite(i) && items[i] ? i : 0].value;
  }
  const current = opts.current;
  let filter = '';
  let cursor = 0;
  let drawableRows = 0;

  const shownItems = () => {
    const base = items.filter((it) => it.value !== 'skip');
    if (!filter) return base;
    const f = filter.toLowerCase();
    return base.filter((it) => `${it.label} ${it.description || ''}`.toLowerCase().includes(f));
  };

  // A line wider than the terminal wraps over several screen rows. Counting
  // logical lines instead of screen rows mispositions the cursor-move-up on
  // the next redraw, so old frames pile up — the "duplicates mess".
  const screenRows = (s) => {
    const plain = s.replace(/\x1b\[[0-9;]*m/g, '');
    let w = 0;
    for (const ch of plain) {
      const c = ch.codePointAt(0);
      const wide = (c >= 0x1100 && c <= 0x115f) || (c >= 0x2e80 && c <= 0x4dff) ||
        (c >= 0xa000 && c <= 0xa4cf) || (c >= 0xac00 && c <= 0xd7a3) ||
        (c >= 0xf900 && c <= 0xfaff) || (c >= 0xfe30 && c <= 0xfe4f) ||
        (c >= 0xff00 && c <= 0xff60) || (c >= 0xffe0 && c <= 0xffe6) ||
        (c >= 0x1f300 && c <= 0x1f64f) || (c >= 0x1f900 && c <= 0x1f9ff);
      w += wide ? 2 : 1;
    }
    return Math.max(1, Math.ceil(w / (process.stdout.columns || 80)));
  };

  const render = () => {
    if (drawableRows) process.stdout.write(`\x1b[${drawableRows}F`);
    const shown = shownItems();
    cursor = Math.max(0, Math.min(cursor, Math.max(0, shown.length - 1)));
    const lines = [];
    lines.push(cyan(title) + (filter ? dim(`  (filter: ${filter})`) : dim('  type to filter, ↑/↓ move, Tab/Enter pick')));
    if (!shown.length) lines.push(dim('  no matches — press Esc to clear the filter'));
    shown.forEach((it, r) => {
      const disabled = it.enabled === false;
      const active = r === cursor;
      let mark;
      if (disabled) mark = '  ' + dim('·');
      else mark = active ? green('❯ ') : '  ';
      const check = it.value === current && !disabled ? yellow(' ●') : '';
      const desc = it.description ? (disabled ? dim(`  not installed`) : dim(`  ${it.description}`)) : '';
      const label = disabled ? dim(it.label) : it.label;
      lines.push(`${mark}${label}${desc}${check}`);
    });
    if (opts.footer) lines.push(dim(`  ${opts.footer}`));
    // Erase from the block start down (wrapped rows included), then redraw.
    const rows = lines.reduce((n, l) => n + screenRows(l), 0);
    process.stdout.write('\x1b[J\n' + lines.join('\n') + '\n');
    drawableRows = rows + 1;
  };

  return new Promise((resolve) => {
    ensureKeypress();
    process.stdin.setRawMode(true);
    process.stdin.resume();
    const done = (v) => {
      process.stdin.setRawMode(false);
      process.stdin.removeListener('keypress', onKey);
      process.stdin.pause();
      process.stdout.write('\n');
      resolve(v);
    };
    const nextEnabled = (from, step) => {
      const shown = shownItems();
      if (!shown.length) return from;
      let i = from;
      for (let n = 0; n < shown.length; n++) {
        i = Math.max(0, Math.min(shown.length - 1, i + step));
        if (shown[i].enabled !== false) return i;
        if (i === 0 || i === shown.length - 1) return from; // hit an end
      }
      return from;
    };
    const onKey = (str, key) => {
      if (!key) return;
      if (key.ctrl && key.name === 'c') { done(opts.cancelValue); return; }
      if (key.name === 'up') { cursor = nextEnabled(cursor, -1); render(); return; }
      if (key.name === 'down') { cursor = nextEnabled(cursor, 1); render(); return; }
      if (key.name === 'return' || key.name === 'enter' || key.name === 'tab') {
        const shown = shownItems();
        const item = shown[cursor];
        if (item && item.enabled !== false) done(item.value);
        return;
      }
      if (key.name === 'escape') { filter = ''; cursor = 0; render(); return; }
      if (key.name === 'backspace') { filter = filter.slice(0, -1); cursor = 0; render(); return; }
      if (str && str.length === 1 && str >= ' ') { filter += str; cursor = 0; render(); }
    };
    render();
    process.stdin.on('keypress', onKey);
  });
}

async function promptText(title, initial = '', validate) {
  if (!isTTY) return process.env.SEPPY_TEXT ?? initial;
  let value = initial;
  ensureKeypress();
  process.stdin.setRawMode(true);
  process.stdin.resume();
  process.stdout.write(cyan(title) + dim(' (Enter to accept, Esc to cancel)') + ' ' + value);
  return new Promise((resolve) => {
    const done = (v) => {
      process.stdin.setRawMode(false);
      process.stdin.removeListener('keypress', onKey);
      process.stdin.pause();
      process.stdout.write('\n');
      resolve(v);
    };
    const redraw = () => {
      process.stdout.write('\r\x1b[2K' + cyan(title) + ' ' + value);
      const err = validate ? validate(value) : null;
      if (err) process.stdout.write(dim(`  ${err}`));
    };
    const onKey = (str, key) => {
      if (!key) return;
      if (key.ctrl && key.name === 'c') { done(undefined); return; }
      if (key.name === 'return' || key.name === 'enter') {
        const err = validate ? validate(value) : null;
        if (!err) done(value.trim());
        return;
      }
      if (key.name === 'escape') { done(undefined); return; }
      if (key.name === 'backspace') { value = value.slice(0, -1); redraw(); return; }
      if (str && str.length === 1 && str >= ' ') { value += str; redraw(); }
    };
    process.stdin.on('keypress', onKey);
    redraw();
  });
}

// ---------------------------------------------------------------------------
// Model discovery
// ---------------------------------------------------------------------------

function defaultModelRoots() {
  const home = os.homedir();
  return [path.join(home, 'AI', 'Models'), path.join(home, 'AI')];
}

function listModels() {
  const roots = config.modelFolders && config.modelFolders.length
    ? config.modelFolders
    : defaultModelRoots();
  const models = [];
  const seen = new Set();
  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    let entries;
    try { entries = fs.readdirSync(root, { withFileTypes: true }); } catch { continue; }
    for (const e of entries) {
      if (!e.isDirectory() || e.name.startsWith('.') || seen.has(path.join(root, e.name).toLowerCase())) continue;
      const dir = path.join(root, e.name);
      let sub;
      try { sub = fs.readdirSync(dir, { withFileTypes: true }); } catch { continue; }
      let gguf = null;
      let safetensors = false;
      for (const s of sub) {
        if (!s.isFile()) continue;
        if (/\.gguf$/i.test(s.name) && !/-0000[2-9]-of-/.test(s.name)) gguf = s.name;
        if (/^model\.safetensors$/i.test(s.name)) safetensors = true;
      }
      if (gguf) {
        seen.add(dir.toLowerCase());
        models.push({ label: e.name, path: path.join(dir, gguf), root: dir });
      } else if (safetensors) {
        seen.add(dir.toLowerCase());
        models.push({ label: e.name, path: dir, root: dir });
      }
    }
  }
  return models;
}

function findDrafterPath(modelPath) {
  // An explicit drafter path (config) always wins.
  const configured = String(config.drafterPath || '').trim();
  if (configured) {
    const p = configured.replace(/^~(?=[\\/]|$)/, os.homedir());
    try {
      if (fs.existsSync(path.join(path.resolve(p), 'model.safetensors'))) return path.resolve(p);
    } catch { /* ignore */ }
  }
  const dir = fs.existsSync(modelPath) && fs.statSync(modelPath).isDirectory()
    ? modelPath : path.dirname(modelPath);

  // Seppia's own conventions: <MODEL>/dflash2 and <MODEL>-DFlash2 next to it.
  const direct = [
    path.join(dir, 'dflash2'),
    `${dir}-DFlash2`,
    `${dir}-dflash2`,
  ];
  for (const c of direct) {
    try {
      if (fs.existsSync(path.join(c, 'model.safetensors'))) return c;
    } catch { /* ignore */ }
  }

  // Otherwise search: walk up at most 3 levels (so a model in a nested folder
  // can still find a drafter kept beside its root, e.g. Models\Qwen4-35B-A3B-Dflash2),
  // then any folder whose name mentions the drafter and that holds weights.
  let cur = dir;
  for (let up = 0; up <= 3; up++) {
    let entries;
    try { entries = fs.readdirSync(cur, { withFileTypes: true }); } catch { break; }
    for (const e of entries) {
      if (!e.isDirectory() || e.name.startsWith('.')) continue;
      if (!/dflash/i.test(e.name)) continue;
      for (const f of ['model.safetensors', 'consolidated.safetensors']) {
        try {
          if (fs.existsSync(path.join(cur, e.name, f))) return path.join(cur, e.name);
        } catch { /* ignore */ }
      }
    }
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return undefined;
}

// ---------------------------------------------------------------------------
// Server control
// ---------------------------------------------------------------------------

// List LoRA adapters inside a folder: *.gguf or *.safetensors files, plus any
// subfolder that looks like a PEFT adapter (has adapter_config.json).
function listLoraAdapters(dir) {
  const out = [];
  let entries;
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return out; }
  for (const e of entries) {
    if (e.name.startsWith('.')) continue;
    const full = path.join(dir, e.name);
    if (e.isFile() && /\.(gguf|safetensors)$/i.test(e.name)) { out.push(full); continue; }
    if (e.isDirectory() && fs.existsSync(path.join(full, 'adapter_config.json'))) out.push(full);
  }
  return out;
}

function probeServer(timeoutMs = 1500) {
  return new Promise((resolve) => {
    const req = http.get(
      { host: '127.0.0.1', port: config.port, path: '/health', timeout: timeoutMs },
      (res) => { res.resume(); resolve(res.statusCode < 500); });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
  });
}

async function waitForReady(timeoutMs = 120000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (await probeServer(2000)) return true;
    await new Promise((r) => setTimeout(r, 2000));
  }
  return false;
}

function findSeppiaExe() {
  if (config.seppiaExe) {
    try { if (fs.existsSync(config.seppiaExe)) return config.seppiaExe; } catch { /* ignore */ }
  }
  const r = spawnSync(IS_WIN ? 'where.exe' : 'which', ['seppia'], { encoding: 'utf8' });
  if (r.status === 0) {
    const first = (r.stdout || '').split(/\r?\n/).find(Boolean);
    if (first && first.trim() && fs.existsSync(first.trim())) return first.trim();
  }
  const candidates = IS_WIN
    ? [
      path.join(os.homedir(), 'AppData', 'Local', 'seppia', 'bin', 'seppia.exe'),
      path.join(os.homedir(), '.local', 'bin', 'seppia'),
      '/usr/local/bin/seppia',
    ]
    : [
      path.join(os.homedir(), '.local', 'bin', 'seppia'),
      path.join(os.homedir(), '.cargo', 'bin', 'seppia'),
      '/usr/local/bin/seppia',
      '/usr/bin/seppia',
      '/opt/seppia/seppia',
    ];
  for (const c of candidates) {
    try { if (fs.existsSync(c)) return c; } catch { /* ignore */ }
  }
  return null;
}

function buildArgs(modelPath) {
  const args = ['serve', path.resolve(modelPath)];
  if (config.host) args.push('--host', config.host);
  if (config.drafter && config.drafter !== 'none') {
    args.push('--drafter', config.drafter);
    if (config.drafter === 'dflash2') {
      const dp = findDrafterPath(modelPath);
      if (dp) args.push('--drafter-path', dp);
    }
  }
  if (config.quant) args.push('--quant', config.quant);
  args.push('--ctx', ctxSpec(activeCtx > 0 ? activeCtx : config.contextSize));
  const prefillChunk = Number(config.prefillChunk) || 0;
  if (prefillChunk > 0) args.push('--prefill-chunk', String(prefillChunk));
  // Seppia wants the value glued on for these: `--vision=off`, not `--vision off`.
  const reserve = Number(config.thinkingReserve) || 0;
  if (reserve > 0) args.push(`--thinking-answer-reserve=${reserve}`);
  const guard = String(config.thinkingGuard || '').trim();
  if (guard) args.push(`--thinking-loop-guard=${guard}`);
  const visionMode = String(config.vision || '').trim();
  if (visionMode) args.push(`--vision=${visionMode}`);
  const visionPath = expand(String(config.visionPath || '').trim());
  // The engine rejects --vision-path together with --vision=off.
  if (visionPath && visionMode !== 'off') args.push(`--vision-path=${visionPath}`);
  if (config.embedHost) args.push('--embed-host');
  if (config.vramBudget) args.push('--vram-budget', config.vramBudget);
  if (config.kvHostBudget) args.push('--kv-host-budget', config.kvHostBudget);
  if (config.kvDisk) args.push('--kv-disk', config.kvDisk);
  const loraDir = expand(String(config.loraDir || ''));
  if (loraDir) for (const a of listLoraAdapters(loraDir)) args.push('--lora', a);
  for (const entry of config.loraAdapters || []) {
    const p = expand(String(entry).trim());
    if (p) args.push('--lora', p);
  }
  args.push('--port', String(config.port));
  const keyFile = resolveApiKey(modelPath);
  if (keyFile) args.push('--api-key-file', keyFile);
  const extra = (config.extraArgs || '').trim();
  if (extra) args.push(...extra.split(/\s+/).filter(Boolean));
  return args;
}

// Candidate key files, in priority order: the configured path, then well-known
// locations (the seppia-runner extension's default, and next to the model).
function knownKeyFiles(modelPath) {
  const list = [];
  const configured = expand(config.apiKeyPath || '');
  if (configured) list.push(configured);
  list.push(path.join(os.homedir(), 'AI', 'Seppia', 'api.key'));
  if (modelPath) {
    let dir;
    try {
      dir = fs.statSync(modelPath).isDirectory() ? modelPath : path.dirname(modelPath);
    } catch { dir = path.dirname(modelPath); }
    list.push(path.join(dir, 'api.key'));
  }
  return [...new Set(list)];
}

// Returns an existing key file if one is found anywhere known, otherwise
// generates a fresh key at the configured location. Adoption matters: a key
// file already in use (by the VS Code extension, Copilot, or a running server)
// must win over generating a second, incompatible key.
function resolveApiKey(modelPath) {
  for (const candidate of knownKeyFiles(modelPath)) {
    try {
      if (fs.existsSync(candidate)) {
        if (candidate !== expand(config.apiKeyPath || '')) {
          config.apiKeyPath = candidate;
          saveConfig();
        }
        return candidate;
      }
    } catch { /* skip unreadable candidate */ }
  }
  const target = expand(config.apiKeyPath || DEFAULTS.apiKeyPath);
  try {
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, 'sk-' + crypto.randomBytes(24).toString('hex') + '\n');
    return target;
  } catch {
    return null;
  }
}

// All seppia.exe PIDs (the server binary). Used to spot strays: a hung or
// forgotten instance keeps gigabytes of host RAM pinned, and the next server
// then fails at open_engine with a host-pin-budget error.
function seppiaPids() {
  if (IS_WIN) {
    const r = spawnSync('tasklist', ['/FI', 'IMAGENAME eq seppia.exe', '/FO', 'CSV', '/NH'], { encoding: 'utf8' });
    return (r.stdout || '').split(/\r?\n/)
      .map((l) => l.split('","')[1])
      .filter((p) => p && /^\d+$/.test(p))
      .map(Number);
  }
  const r = spawnSync('pgrep', ['-x', 'seppia'], { encoding: 'utf8' });
  return (r.stdout || '').split(/\r?\n/).filter(Boolean).map(Number);
}

function killSeppiaProcesses(pids) {
  for (const pid of pids || []) {
    try {
      if (IS_WIN) spawnSync('taskkill', ['/PID', String(pid), '/F'], { encoding: 'utf8' });
      else process.kill(pid, 'SIGTERM');
    } catch { /* already gone */ }
  }
}

async function startServer() {
  if (!DRY_RUN && await probeServer()) {
    console.log(yellow('A server is already answering on port ' + config.port + ' — adopting it.'));
    return true;
  }
  const models = listModels();
  let modelPath = expand(config.modelPath || '');
  if (!modelPath || !fs.existsSync(modelPath)) {
    if (models.length === 0) {
      console.error('No models found. Add folders via `seppi config` (model folders).');
      return false;
    }
    modelPath = models[0].path;
    config.modelPath = modelPath;
    saveConfig();
  }
  const exe = findSeppiaExe();
  if (!exe) {
    console.error('Could not find the `seppia` executable. Install seppia or set SEPPPI_EXE.');
    return false;
  }
  // A previous seppia can outlive its port (hung/crashed) while keeping its
  // host-RAM expert tier pinned — the new server then dies at open_engine.
  // Offer to clear strays before starting instead of failing mysteriously.
  const strays = seppiaPids();
  if (strays.length) {
    if (isTTY) {
      const act = await pick('A seppia process is already running', [
        { label: 'Stop it and start fresh', description: `PID ${strays.join(', ')} — holding model RAM`, value: 'kill' },
        { label: 'Start anyway', description: 'the old process may be idle; risk: not enough free RAM', value: 'go' },
        { label: 'Cancel', value: 'cancel' },
      ], { current: 'kill' });
      if (act === undefined || act === 'cancel') return false;
      if (act === 'kill') {
        killSeppiaProcesses(strays);
        await new Promise((r) => setTimeout(r, 1500));
      }
    } else {
      console.log(yellow(`warning: seppia already running (PID ${strays.join(', ')}) — a second instance may fail on host RAM`));
    }
  }
  if (config.drafter === 'dflash2' && !findDrafterPath(modelPath)) {
    console.log(yellow('warning: dflash2 selected but no drafter weights found next to the model'));
  }
  const args = buildArgs(modelPath);

  const keyIdx = args.indexOf('--api-key-file');
  const keyShown = keyIdx >= 0 ? path.basename(args[keyIdx + 1]) + ' @ ' + path.dirname(args[keyIdx + 1]) : 'none';
  const shownCtx = ctxSpec(activeCtx > 0 ? activeCtx : config.contextSize);
  const visionShown = [config.vision || 'auto', config.visionPath ? path.basename(config.visionPath) : null].filter(Boolean).join(' + ');
  console.log(cyan(`Starting seppia: model=${path.basename(modelPath)} drafter=${config.drafter} ctx-max=${shownCtx} vision=${visionShown} port=${config.port} host=${config.host || '(default)'}`));
  console.log(cyan(`             api key: ${keyShown}`));
  console.log(dim(`Server log: ${LOG_FILE}`));

  if (DRY_RUN) {
    console.log(yellow('dry run — not starting the server. Command would be:'));
    console.log(dim('  seppia ' + args.join(' ')));
    return true;
  }

  // Re-check right before spawning: another Seppi window (or the VS Code
  // extension) may have started a server while we were preparing. Only one
  // server ever runs per port.
  if (await probeServer()) {
    console.log(yellow('A Seppia server came up while Seppi was preparing — not starting a second one.'));
    return true;
  }

  fs.mkdirSync(CONFIG_DIR, { recursive: true });

  if (IS_WIN) {
    // The window runs a generated PowerShell wrapper that tees the server's
    // output to both this console and the log file, so the (minimized) window
    // actually shows the server instead of an empty cmd prompt.
    const ps1 = path.join(CONFIG_DIR, 'run-server.ps1');
    fs.mkdirSync(CONFIG_DIR, { recursive: true });
    const q = (s) => `'${String(s).replace(/'/g, "''")}'`;
    const script = [
      '# Generated by seppi on each start — do not edit.',
      "$ErrorActionPreference = 'Continue'",
      '[Console]::OutputEncoding = [System.Text.Encoding]::UTF8',
      `$exe = ${q(exe)}`,
      `$arguments = @(${args.map(q).join(', ')})`,
      `$log = ${q(LOG_FILE)}`,
      '$utf8 = New-Object System.Text.UTF8Encoding($false)',
      '& $exe @arguments 2>&1 | ForEach-Object {',
      '  $line = "$_"',
      '  Write-Host $line',
      '  [System.IO.File]::AppendAllText($log, $line + [Environment]::NewLine, $utf8)',
      '}',
    ].join('\r\n');
    fs.writeFileSync(ps1, script);
    // `detached` keeps the server alive after Seppi exits, but on its own it
    // gives the child a console that Windows raises over the launching shell.
    // Handing that console to `start /min` parks the window in the taskbar
    // instead of covering the terminal.
    const child = spawn('cmd.exe', ['/d', '/s', '/c',
      `start /min "Seppia server" powershell -NoProfile -ExecutionPolicy Bypass -File "${ps1}"`], {
      detached: true,
      stdio: 'ignore',
      cwd: path.dirname(path.resolve(modelPath)),
      windowsVerbatimArguments: true,
      windowsHide: true,
    });
    child.on('error', () => {});
    child.unref();
  } else {
    const out = fs.openSync(LOG_FILE, 'a');
    const child = spawn(exe, args, {
      detached: true,
      stdio: ['ignore', out, out],
      cwd: path.dirname(path.resolve(modelPath)),
    });
    child.unref();
  }

  console.log(green('Server launched — starting in the background.') + dim(' Follow with `seppi logs`.'));
  return true;
}

async function stopServer() {
  let r;
  if (IS_WIN) {
    const ps = '$c = Get-NetTCPConnection -LocalPort ' + config.port + ' -State Listen -ErrorAction SilentlyContinue; ' +
      'if ($c) { $c | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }; \'stopped\' } else { \'none\' }';
    r = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', ps], { encoding: 'utf8' });
  } else {
    // lsof is missing on minimal Linux installs — fall back to fuser, then ss.
    const sh = [
      'if command -v lsof >/dev/null 2>&1; then',
      'lsof -ti tcp:' + config.port + ' 2>/dev/null | xargs -r kill;',
      'elif command -v fuser >/dev/null 2>&1; then',
      'fuser -k -n tcp ' + config.port + ' >/dev/null 2>&1;',
      'elif command -v ss >/dev/null 2>&1; then',
      'ss -lptnH "sport = :' + config.port + '" 2>/dev/null | grep -oE "pid=[0-9]+" | cut -d= -f2 | sort -u | xargs -r kill;',
      'fi',
      'echo done',
    ].join('\n');
    r = spawnSync('sh', ['-c', sh], { encoding: 'utf8' });
  }
  const out = ((r.stdout || '') + (r.stderr || '')).trim();
  if (out.includes('stopped')) {
    console.log(green('Server stopped.'));
  } else {
    console.log('No server is listening on port ' + config.port + '.');
  }
}

function tailLog(lines = 40) {
  try {
    const content = fs.readFileSync(LOG_FILE, 'utf8');
    const tail = content.split(/\r?\n/).slice(-lines);
    console.log(tail.join('\n'));
  } catch {
    console.log('(no log yet at ' + LOG_FILE + ')');
  }
}

// ---------------------------------------------------------------------------
// Startup watch: warm KV prefix + recover from VRAM refusals
// ---------------------------------------------------------------------------

// Seppia refuses to park prefixes shorter than --min-park-tokens (default
// 256), so the warmup payload needs a genuinely long system prompt.
const WARMUP_SYSTEM = 'You are an expert AI coding assistant integrated into Visual Studio Code. You help software engineers write, understand, debug, refactor, and document code across many programming languages, frameworks, and build systems. When answering, prefer clear, idiomatic, production-ready code; explain non-obvious choices briefly; and respect the conventions of the surrounding codebase, including naming, formatting, error handling, and test style. For questions about code, base your answer on what the code actually does, citing the relevant files and symbols rather than guessing. For edits, produce minimal, targeted changes that preserve existing behavior unless a change is explicitly requested. Never invent APIs, files, configuration values, or command-line flags; if something is unknown, say so and propose how to find out. When a task is ambiguous, state your assumptions and proceed with the most reasonable interpretation instead of stalling. Verify that your changes compile and that existing tests still pass before presenting them, and call out any environment-specific steps such as installing dependencies or setting configuration. Prefer simple solutions over clever ones, and delete dead code rather than leaving it commented out. When unsure about a detail, read the relevant source before answering rather than relying on memory. Format responses in Markdown with fenced code blocks that include a language identifier, and keep prose concise unless the user asks for depth.';
const WARMUP_USER = 'Summarize the main features of the Visual Studio Code editor.';

function warmupEngineArgs(modelPath) {
  const args = [path.resolve(modelPath)];
  if (config.drafter && config.drafter !== 'none') {
    args.push('--drafter', config.drafter);
    if (config.drafter === 'dflash2') {
      const dp = findDrafterPath(modelPath);
      if (dp) args.push('--drafter-path', dp);
    }
  }
  if (config.quant) args.push('--quant', config.quant);
  args.push('--ctx', ctxSpec(activeCtx > 0 ? activeCtx : config.contextSize));
  const prefillChunk = Number(config.prefillChunk) || 0;
  if (prefillChunk > 0) args.push('--prefill-chunk', String(prefillChunk));
  const visionMode = String(config.vision || '').trim();
  if (visionMode) args.push(`--vision=${visionMode}`);
  const visionPath = expand(String(config.visionPath || '').trim());
  // The engine rejects --vision-path together with --vision=off.
  if (visionPath && visionMode !== 'off') args.push(`--vision-path=${visionPath}`);
  if (config.embedHost) args.push('--embed-host');
  if (config.kvHostBudget) args.push('--kv-host-budget', config.kvHostBudget);
  if (config.kvDisk) args.push('--kv-disk', config.kvDisk);
  return args;
}

// Park a warm prefix so turn 1 of every session restores instead of
// re-prefilling. Skipped when the engine+prompt combination is unchanged.
// Runs non-blocking (the agent picker / TUI owns the screen while it works):
// resolves to 'ok' | 'failed' | null and lets the caller print the outcome.
async function warmupServer(modelPath, exe) {
  if (config.warmup === false) return null;
  const engineArgs = warmupEngineArgs(modelPath);
  const key = crypto.createHash('sha256')
    .update(JSON.stringify({ exe, engineArgs, system: WARMUP_SYSTEM, user: WARMUP_USER }))
    .digest('hex').slice(0, 32);
  if (config.warmupKey === key) return null;
  const payloadFile = path.join(CONFIG_DIR, 'warmup.json');
  fs.mkdirSync(CONFIG_DIR, { recursive: true });
  fs.writeFileSync(payloadFile, JSON.stringify({
    messages: [
      { role: 'system', content: WARMUP_SYSTEM },
      { role: 'user', content: WARMUP_USER },
    ],
    tools: [],
  }));
  console.log(cyan('Warming up KV cache in the background (one-time per config change)…'));
  const code = await new Promise((resolve) => {
    const child = spawn(exe, ['warmup', ...engineArgs, '--messages', payloadFile],
      { stdio: 'ignore', windowsHide: true });
    child.on('error', () => resolve(1));
    child.on('exit', (c) => resolve(c ?? 1));
  });
  if (code === 0) {
    config.warmupKey = key;
    saveConfig();
    return 'ok';
  }
  return 'failed';
}

// Watch the server log after launch: succeed silently once /health answers,
// catch the KV-cache VRAM refusal and offer a context that fits, or catch a
// cudaErrorIllegalAddress GPU crash and offer a degraded restart.
// 'retry' means a restart was kicked off — watch again.
async function watchStartup() {
  const t0 = Date.now();
  const deadline = t0 + 180000;
  let pos = 0;
  try { pos = fs.statSync(LOG_FILE).size; } catch { /* not created yet */ }
  let tail = '';
  let scanned = 0;   // chars of tail already reported as errors
  let lastErr = '';
  let lastInfo = '';
  let beat = t0;
  while (Date.now() < deadline) {
    if (await probeServer(1000)) {
      console.log(green(`Server is ready (${Math.round((Date.now() - t0) / 1000)}s).`));
      return 'ready';
    }
    try {
      const size = fs.statSync(LOG_FILE).size;
      if (size < pos) { pos = 0; tail = ''; scanned = 0; } // log truncated/rotated
      if (size > pos) {
        const fd = fs.openSync(LOG_FILE, 'r');
        try {
          const chunk = Buffer.alloc(Math.min(size - pos, 1 << 20));
          fs.readSync(fd, chunk, 0, chunk.length, pos);
          pos = size;
          tail = (tail + chunk.toString('utf8')).slice(-8192);
          if (scanned > tail.length) scanned = 0;
        } finally { fs.closeSync(fd); }
      }
    } catch { /* log not writable yet */ }
    // Surface engine errors as they land — never die silently while the
    // server flails, and keep the last line for the heartbeat.
    for (const line of tail.slice(scanned).split('\n')) {
      const t = line.trim();
      if (!t) continue;
      if (/\[error\]/i.test(t)) { if (t !== lastErr) { lastErr = t; console.log(yellow(t)); } }
      else lastInfo = t;
    }
    scanned = tail.length;
    const m = tail.match(/requested context \((\d+) tokens?, ([\d.]+) MiB KV\) exceeds .*?\(([\d.]+) MiB\)/);
    if (m) {
      return (await handleVramShortfall(m)) ? 'retry' : 'dismissed';
    }
    const vm = tail.match(/VisionMode::(\w+) needs ([\d.]+) MiB peak VRAM, but only ([\d.]+) MiB is available/i);
    if (vm) {
      return (await handleVisionVram(vm)) ? 'retry' : 'dismissed';
    }
    if (HOST_PIN_RE.test(tail)) {
      return (await handleHostPin()) ? 'retry' : 'dismissed';
    }
    if (GPU_CRASH_RE.test(tail)) {
      return (await handleGpuCrash()) ? 'retry' : 'dismissed';
    }
    if (Date.now() - beat > 15000) {
      beat = Date.now();
      console.log(dim(`  … starting (${Math.round((Date.now() - t0) / 1000)}s)${lastInfo ? ' · ' + lastInfo.slice(-110) : ''}`));
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
  return 'timeout';
}

// Seppia refused to start: KV for --ctx does not fit VRAM. With the auto:CAP
// emission this error should no longer occur (the server fits the context to
// free VRAM itself) — this is the safety net for a fixed ctx (SEPPIA_CTX env,
// older server). Offer the largest context that fits (10% headroom, 4K
// granularity) and restart if asked. Returns true when a restart was initiated.
async function handleVramShortfall(m) {
  const wantTokens = parseInt(m[1], 10);
  const wantMiB = parseFloat(m[2]);
  const haveMiB = parseFloat(m[3]);
  console.log(yellow(`KV needs ${wantMiB} MiB for ${wantTokens} tokens; only ${haveMiB} MiB was free.`));
  const fit = Math.floor((wantTokens * (haveMiB * 0.9)) / wantMiB / 4096) * 4096;
  if (fit < 4096) {
    console.log(yellow('Not even a 4K context fits — free GPU memory and try again.'));
    return;
  }
  if (!isTTY) {
    console.log(yellow(`Re-run with --ctx auto:${fit} (or free GPU memory) to start.`));
    return;
  }
  const restartLabel = `Restart with ${fmtCtx(fit)} context`;
  const choice = await pick('Seppia ran out of VRAM', [
    { label: restartLabel, description: `~${Math.round(fit * wantMiB / wantTokens)} MiB KV`, value: 'restart' },
    { label: 'Choose size…', value: 'choose' },
    { label: 'Dismiss', value: 'dismiss' },
  ]);
  let target = fit;
  if (choice === 'choose') {
    const items = CTX_PRESETS.map((n, i) => ({ label: CTX_LABELS[i], value: n }));
    const p = await pick('Context size', items, { current: fit });
    if (p === undefined) return;
    target = p;
  } else if (choice !== 'restart') {
    return;
  }
  activeCtx = target; // this process only — the saved preference stays untouched
  await stopServer();
  await new Promise((r) => setTimeout(r, 1500));
  await startServer();
  return true;
}

// seppia died with cudaErrorIllegalAddress — an illegal GPU memory access,
// usually VRAM overcommit during generation (no --vram-budget cap, KV cache
// squeezed the compute buffers). The server is gone; offer a restart at half
// the context so the KV cache leaves headroom. Same shape as the VRAM-
// shortfall recovery: this-process override, saved preference untouched.
const GPU_CRASH_RE = /cudaErrorIllegalAddress|illegal memory access/i;

// open_engine refused: the model's spilled experts need more pinned host RAM
// than the safe budget allows — almost always a stray seppia process still
// holding its RAM (see seppiaPids). Offered once; after a failed retry only
// the kill path remains, so this can't loop forever.
const HOST_PIN_RE = /exceeding remaining safe host pin budget|SEPPIA_HOST_PIN_LIMIT_MB/;
let hostPinRetried = false;

async function handleHostPin() {
  console.log(yellow("Server could not start: not enough free host RAM for the model's spilled experts."));
  console.log(yellow('Usual cause: another seppia process is still holding its RAM (hung or started elsewhere).'));
  if (!isTTY) {
    console.log(yellow('Free host RAM (or stop other seppia instances) and start again.'));
    return false;
  }
  const items = [{ label: 'Stop other seppia processes and retry', value: 'kill' }];
  if (!hostPinRetried) items.push({ label: 'Retry as-is', value: 'retry' });
  items.push({ label: 'Dismiss', value: 'dismiss' });
  const choice = await pick('Host RAM too full', items);
  if (choice === 'kill') {
    hostPinRetried = true;
    killSeppiaProcesses(seppiaPids());
    await new Promise((r) => setTimeout(r, 1500));
    await stopServer(); // also frees the port if a zombie still holds it
    await new Promise((r) => setTimeout(r, 500));
    await startServer();
    return true;
  }
  if (choice === 'retry') {
    hostPinRetried = true;
    await startServer();
    return true;
  }
  return false;
}

// The KV auto-fit can swallow the VRAM headroom VisionMode::dynamic reserves
// (it needs ~1 GiB peak above the KV cache). The weights-only form the VS
// Code runner uses makes no such reservation, so offer the forms that fit.
let visionVramRetried = false;

async function handleVisionVram(m) {
  console.log(yellow(`Vision mode "${m[1]}" needs ${m[2]} MiB of VRAM headroom; only ${m[3]} MiB was free.`));
  console.log(yellow('The auto-fitted KV cache usually eats exactly that headroom.'));
  if (!isTTY) {
    console.log(yellow('Retry without the mode (--vision-path only), free VRAM, or lower the context cap.'));
    return false;
  }
  if (visionVramRetried) {
    console.log(yellow('Still not enough VRAM — freeing up and retrying would just loop. Lower the context cap or free VRAM.'));
    return false;
  }
  const choice = await pick('Vision would not fit in VRAM', [
    { label: 'Retry with vision auto', description: 'server picks what fits', value: 'auto' },
    { label: 'Retry without a vision mode', description: 'weights only — same as the VS Code runner', value: '' },
    { label: 'Retry with vision off', description: 'no vision tower this run', value: 'off' },
    { label: 'Dismiss', value: 'dismiss' },
  ]);
  if (choice === undefined || choice === 'dismiss') return false;
  visionVramRetried = true;
  config.vision = choice;
  saveConfig();
  await stopServer();
  await new Promise((r) => setTimeout(r, 1500));
  await startServer();
  return true;
}

async function handleGpuCrash() {
  console.log(yellow('GPU crash detected (cudaErrorIllegalAddress) — the server hit an illegal memory access.'));
  console.log(yellow('Usual cause: VRAM overcommit. A smaller context frees KV-cache headroom.'));
  const cur = activeCtx > 0 ? activeCtx : config.contextSize;
  const half = cur > 4096 ? Math.max(4096, Math.floor(cur / 2 / 4096) * 4096) : 0;
  const retryLabel = half > 0 ? `Restart with ${fmtCtx(half)} context` : 'Restart server';
  if (!isTTY) {
    console.log(yellow(half > 0
      ? `Re-run with --ctx auto:${half} (or free GPU memory) to start.`
      : 'Free GPU memory and start again.'));
    return false;
  }
  const items = half > 0
    ? [
      { label: retryLabel, value: 'restart' },
      { label: 'Choose size…', value: 'choose' },
      { label: 'Dismiss', value: 'dismiss' },
    ]
    : [
      { label: retryLabel, value: 'restart' },
      { label: 'Dismiss', value: 'dismiss' },
    ];
  const choice = await pick('Seppia crashed (GPU)', items);
  let target = half;
  if (choice === 'choose') {
    const p = await pick('Context size', CTX_PRESETS.map((n, i) => ({ label: CTX_LABELS[i], value: n })), { current: half || undefined });
    if (p === undefined) return false;
    target = p;
  } else if (choice !== 'restart') {
    return false;
  }
  if (target > 0) activeCtx = target; // this process only — saved preference untouched
  await stopServer();
  await new Promise((r) => setTimeout(r, 1500));
  await startServer();
  return true;
}

// ---------------------------------------------------------------------------
// Coding-agent discovery & launch
// ---------------------------------------------------------------------------

// Extra directories agents commonly install into even when the user's PATH
// was never updated (Windows PATH edits don't reach already-open shells).
const EXTRA_BIN_DIRS = [
  path.join(os.homedir(), '.local', 'bin'),
  path.join(os.homedir(), 'AppData', 'Roaming', 'npm'),
  path.join(os.homedir(), 'AppData', 'Local', 'Microsoft', 'WinGet', 'Links'),
  path.join(os.homedir(), '.cargo', 'bin'),
  path.join(os.homedir(), 'go', 'bin'),
];

function which(name) {
  const r = spawnSync(IS_WIN ? 'where.exe' : 'which', [name], { encoding: 'utf8' });
  if (r.status === 0) {
    const first = (r.stdout || '').split(/\r?\n/).find(Boolean);
    if (first) return first.trim();
  }
  for (const dir of EXTRA_BIN_DIRS) {
    // On Windows prefer directly-spawnable shims (.exe/.cmd/.bat) over
    // extensionless or .ps1 files that cmd.exe cannot run.
    const exts = IS_WIN ? ['.exe', '.cmd', '.bat', '', '.ps1'] : ['', '.sh'];
    for (const ext of exts) {
      const candidate = path.join(dir, name + ext);
      try {
        if (fs.existsSync(candidate)) return candidate;
      } catch { /* ignore */ }
    }
  }
  return null;
}

// Every known agent, marked installed or not (installed ones first).
function listAgents() {
  const installed = [];
  const missing = [];
  for (const a of AGENTS) {
    const p = which(a.name);
    if (p) installed.push({ ...a, path: p, enabled: true });
    else missing.push({ ...a, enabled: false });
  }
  return [...installed, ...missing];
}

async function launchAiCli() {
  const agents = listAgents();
  let items = agents.map((a) => ({
    label: a.name,
    description: a.desc || '',
    value: a.name,
    enabled: a.enabled,
  }));
  // Last used agent always sits at the very top.
  const lastIdx = items.findIndex((it) => it.value === config.lastCli && it.enabled);
  if (lastIdx > 0) items.unshift(...items.splice(lastIdx, 1));
  items.push({ label: '(other…)', description: 'type a command name', value: '__other__', enabled: true });
  const preferred = config.lastCli && agents.some((a) => a.name === config.lastCli && a.enabled)
    ? config.lastCli : 'copilot';
  let choice = await pick('Which agent should I use?', items, {
    current: preferred,
    footer: 'grayed-out agents are not installed',
  });
  if (!choice) return;
  if (choice === '__other__') {
    choice = await promptText('Command to run:', '');
    if (!choice) return;
  }
  const known = agents.find((a) => a.name === choice && a.enabled);
  if (known) {
    config.lastCli = choice;
    saveConfig();
  }
  console.log(cyan(`\nLaunching ${bold(choice)}…`));
  if (config.killServerOnExit) {
    console.log(dim(`(the server stops automatically when ${choice} exits)`));
  } else {
    console.log(dim(`(the server keeps running; \`seppi stop\` to stop it manually)`));
  }
  await new Promise((resolve) => {
    let started = true;
    // Prefer the resolved path: the agent may not be on PATH (e.g. ~/.local/bin).
    const cmd = known && known.path ? known.path : choice;
    const cli = spawn(cmd, [], { stdio: 'inherit', shell: IS_WIN });
    cli.on('error', () => {
      if (started) console.error('Could not run ' + choice + '. Is it installed?');
      started = false;
      resolve();
    });
    cli.on('exit', resolve);
  });
  if (!config.killServerOnExit) {
    console.log(dim('\nSession ended. Server still running — `seppi stop` to stop it, `seppi` to start a new session.'));
    return;
  }
  console.log(dim('\nSession ended — stopping the server.'));
  await stopServer();
}

// ---------------------------------------------------------------------------
// Settings menus
// ---------------------------------------------------------------------------

function fmtCtx(n) {
  const i = CTX_PRESETS.indexOf(n);
  return i >= 0 ? `${CTX_LABELS[i]} (${n.toLocaleString('en-US')} tokens)` : `${n} tokens`;
}

async function pickModel() {
  const models = listModels();
  if (models.length === 0) {
    console.log(yellow('No models found in ' + JSON.stringify(config.modelFolders?.length ? config.modelFolders : defaultModelRoots())));
    const p = await promptText('Path to model (.gguf or folder):', '', (v) => fs.existsSync(expand(v)) ? null : 'not found');
    if (p) { config.modelPath = expand(p); saveConfig(); }
    return;
  }
  const cur = expand(config.modelPath || '');
  const items = models.map((m) => ({ label: m.label, description: m.root, value: m.path }));
  const v = await pick('Model', items, { current: cur });
  if (v) { config.modelPath = v; saveConfig(); }
}

async function pickDrafter() {
  const items = DRAFTERS.map((d) => ({
    label: d === 'mtp' ? 'MTP' : d === 'dflash2' ? 'DFlash2' : d,
    value: d,
  }));
  const v = await pick('Drafter', items, { current: config.drafter });
  if (v) { config.drafter = v; saveConfig(); }
}

async function pickCtx() {
  const items = CTX_PRESETS.map((p, i) => ({ label: CTX_LABELS[i], description: fmtCtx(p), value: p }));
  items.push({ label: 'auto', value: 0 });
  items.push({ label: '(custom…)', value: '__custom__' });
  const v = await pick('Context size maximum', items, { current: config.contextSize });
  if (v === undefined) return;
  if (v === '__custom__') {
    const t = await promptText('Context size maximum in tokens (number, 0 = auto):', String(config.contextSize),
      (x) => /^\d+$/.test(x) ? null : 'enter a positive integer or 0');
    if (t !== undefined && t !== null) { config.contextSize = Number(t); saveConfig(); }
    return;
  }
  config.contextSize = v;
  saveConfig();
}

async function pickHost() {
  const items = (config.hosts || []).map((h) => ({
    label: h || '(omit --host)', value: h,
  }));
  items.push({ label: '(custom…)', value: '__custom__' });
  const v = await pick('Host (bind address)', items, { current: config.host });
  if (v === undefined) return;
  let host = v;
  if (v === '__custom__') {
    const t = await promptText('IP or hostname (empty = omit --host):', '');
    if (t === undefined) return;
    host = t;
    if (host && !config.hosts.includes(host)) { config.hosts.push(host); }
  }
  config.host = host;
  saveConfig();
}

const API_TYPES = ['chat-completions', 'responses', 'messages'];

function apiPath(apiType) {
  return apiType === 'messages' ? '/v1/messages' : `/v1/${apiType}`;
}

// KV presets offset the memory-vs-quality trade-off roughly in order.
const KV_PRESETS = [
  ['seal2', '2-bit SealKV — smallest KV cache'],
  ['seal3', '3-bit SealKV'],
  ['seal4', '4-bit SealKV'],
  ['seal42', '4.2-bit SealKV'],
  ['tq3', '3-bit ternary'],
  ['tq4', '4-bit ternary'],
  ['k8v4', 'int8 keys / 4-bit values'],
  ['fp8', '8-bit float — near-lossless'],
  ['int8', '8-bit integer'],
  ['int4', '4-bit integer'],
  ['fp4', '4-bit float'],
  ['bf16', 'bfloat16 — largest, exact'],
];

// Reserve presets; 0 omits --thinking-answer-reserve entirely.
const RESERVE_PRESETS = [
  [0, 'off — seppia decides'],
  [128, '128 tokens'],
  [256, '256 tokens'],
  [512, '512 tokens'],
  [1024, '1024 tokens'],
  [2048, '2048 tokens'],
];

async function pickKv() {
  const current = String(config.quant || '').trim();
  const items = KV_PRESETS.map(([k, d]) => ({ label: k, description: d, value: `kv=${k}` }));
  items.push({ label: '(custom…)', description: 'full --quant spec', value: '__custom__' });
  items.push({ label: '(omit --quant)', description: 'profile default', value: '' });
  const v = await pick('KV cache quantization', items, { current: current || undefined });
  if (v === undefined) return;
  if (v === '__custom__') {
    const t = await promptText('Quant spec (e.g. kv=seal2,dense=int8; empty = omit):', current);
    if (t === undefined) return;
    config.quant = t.trim();
  } else {
    config.quant = v;
  }
  saveConfig();
}

async function pickReserve() {
  const current = Number(config.thinkingReserve) || 0;
  const items = RESERVE_PRESETS.map(([n, d]) => ({ label: n === 0 ? 'off' : String(n), description: d, value: n }));
  items.push({ label: '(custom…)', description: 'type a token count', value: '__custom__' });
  const v = await pick('Thinking answer reserve', items, { current });
  if (v === undefined) return;
  if (v === '__custom__') {
    const t = await promptText('Reserve tokens (0 = off):', String(current),
      (x) => /^\d+$/.test(x) ? null : 'enter a non-negative integer');
    if (t === undefined) return;
    config.thinkingReserve = Number(t);
  } else {
    config.thinkingReserve = v;
  }
  saveConfig();
}

async function pickGuard() {
  const current = String(config.thinkingGuard || '');
  const v = await pick('Thinking loop guard', [
    { label: 'default', description: 'do not pass the flag (seppia default: off)', value: '' },
    { label: 'on', description: 'close thinking when a trailing n-gram repeats', value: 'on' },
    { label: 'off', description: 'never force-close thinking', value: 'off' },
  ], { current: current || 'default' });
  if (v === undefined) return;
  config.thinkingGuard = v;
  saveConfig();
}

async function pickApiType() {
  const descriptions = {
    'chat-completions': 'OpenAI Chat Completions (/v1/chat/completions)',
    'responses': 'OpenAI Responses (/v1/responses)',
    'messages': 'Anthropic Messages (/v1/messages)',
  };
  const v = await pick('Copilot API type',
    API_TYPES.map((t) => ({ label: t, description: descriptions[t], value: t })),
    { current: config.apiType });
  if (v === undefined) return;
  config.apiType = v;
  saveConfig();
}

async function pickVision() {
  const mode = await pick('Vision mode', [
    { label: 'auto', description: 'server decides (seppia default)', value: 'auto' },
    { label: 'dynamic', description: 'load the tower on demand, unload when idle', value: 'dynamic' },
    { label: 'resident', description: 'keep the tower loaded in memory', value: 'resident' },
    { label: 'on', description: 'always load the vision tower', value: 'on' },
    { label: 'off', description: 'never load it — saves VRAM/RAM', value: 'off' },
    { label: 'default (no flag)', description: "don't pass --vision at all", value: '' },
  ], { current: String(config.vision || '') });
  if (mode === undefined) return;
  config.vision = mode;
  saveConfig();
  // Weights are a separate setting: picking a mode above must never wipe them.
  const cur = String(config.visionPath || '');
  const act = await pick('Vision weights (mmproj)', [
    { label: cur ? path.basename(cur) : '(none set)', description: cur || 'server looks for mmproj next to the model', value: 'keep' },
    { label: 'Set path…', description: 'mmproj-*.gguf or safetensors dir (--vision-path)', value: 'set' },
    { label: 'Clear', description: "don't pass --vision-path", value: 'clear' },
  ], { current: null });
  if (act === undefined) return;
  if (act === 'set') {
    const t = await promptText('mmproj path (empty = omit --vision-path):', cur,
      (x) => (!x || fs.existsSync(expand(x))) ? null : 'path not found');
    if (t === undefined) return;
    config.visionPath = t ? expand(t) : '';
  } else if (act === 'clear') {
    config.visionPath = '';
  }
  saveConfig();
}

const VRAM_PRESETS = ['auto', '4gb', '8gb', '12gb', '16gb', '24gb'];

async function pickVram() {
  const current = String(config.vramBudget || '');
  const items = [
    { label: 'unset', description: "off (fast path) — don't pass --vram-budget", value: '' },
  ];
  for (const p of VRAM_PRESETS) {
    items.push({
      label: p,
      description: p === 'auto'
        ? 'cap at free VRAM — MoE experts spill to host RAM (slower)'
        : `cap VRAM usage at ${p}`,
      value: p,
    });
  }
  items.push({ label: 'manual…', description: 'type any size+unit, e.g. 10.5gb', value: '__manual__' });
  const v = await pick('VRAM budget', items, { current: current || undefined });
  if (v === undefined) return;
  let next = v;
  if (v === '__manual__') {
    const t = await promptText('VRAM cap (size+unit, e.g. 10.5gb; empty = omit):', current,
      (x) => (!x || /^\d+(\.\d+)?\s?(b|k|kb|m|mb|g|gb)$/i.test(x.trim())) ? null : 'use a size with unit, e.g. 8gb');
    if (t === undefined) return;
    next = t.trim().replace(/\s+/g, '').toLowerCase();
  }
  config.vramBudget = next;
  saveConfig();
}

async function pickKvHost() {
  const current = String(config.kvHostBudget || '');
  const items = [
    { label: 'off / unset', description: "don't pass --kv-host-budget (fast path)", value: '' },
    { label: 'auto', description: 'seppia sizes host-RAM KV parking itself', value: 'auto' },
    { label: 'manual…', description: 'cap pinned RAM, e.g. 8gb', value: '__manual__' },
  ];
  const v = await pick('KV host parking', items, { current: current || '' });
  if (v === undefined) return;
  let next = v;
  if (v === '__manual__') {
    const t = await promptText('KV host budget (size+unit, e.g. 8gb; empty = off):', current,
      (x) => (!x || /^\d+(\.\d+)?\s?(b|k|kb|m|mb|g|gb)$/i.test(x.trim())) ? null : 'use a size with unit, e.g. 8gb');
    if (t === undefined) return;
    next = t.trim().replace(/\s+/g, '').toLowerCase();
  }
  config.kvHostBudget = next === 'off' ? '' : next;
  saveConfig();
}

async function pickKvDisk() {
  const current = String(config.kvDisk || '');
  const items = [
    { label: 'off', description: "don't pass --kv-disk — warmup's park step will fail", value: '' },
    { label: 'auto', description: 'default NVMe dir (~/.cache/seppia/kv)', value: 'auto' },
    { label: 'manual…', description: 'custom dir, off, or auto', value: '__manual__' },
  ];
  const v = await pick('KV disk parking', items, { current });
  if (v === undefined) return;
  let next = v;
  if (v === '__manual__') {
    const t = await promptText('KV disk (auto, off, or a directory):', current);
    if (t === undefined) return;
    next = t.trim();
  }
  config.kvDisk = next;
  saveConfig();
}

async function pickLora() {
  const mode = await pick('LoRA', [
    { label: 'pick a folder of adapters', description: 'scan folder for *.gguf / *.safetensors / PEFT dirs', value: 'folder' },
    { label: 'type adapter paths…', description: 'comma-separated (append :scale)', value: 'paths' },
    { label: 'clear all adapters', description: 'stop passing --lora', value: 'clear' },
    { label: 'back', value: '__back__' },
  ]);
  if (mode === '__back__' || mode === undefined) return;
  if (mode === 'clear') { config.loraAdapters = []; saveConfig(); return; }
  if (mode === 'paths') {
    const t = await promptText('LoRA paths, comma-separated (optional :scale):', (config.loraAdapters || []).join(', '));
    if (t === undefined) return;
    config.loraAdapters = t.split(',').map((s) => s.trim()).filter(Boolean);
    saveConfig();
    return;
  }
  const dir = await promptText('LoRA folder:', config.loraDir || '', (x) => (fs.existsSync(x) ? null : 'folder not found'));
  if (dir === undefined || dir === null) return;
  config.loraDir = dir;
  const found = listLoraAdapters(dir);
  if (!found.length) { console.log('No adapters found in that folder.'); return; }
  // toggle-style multi-select: pick adds/removes until user chooses Done
  const chosen = [...(config.loraAdapters || [])];
  for (;;) {
    const items = found.map((f) => ({
      label: `${chosen.includes(f) ? '[x] ' : '[ ] '}${path.basename(f)}`,
      value: f,
    }));
    items.push({ label: 'Done', description: `save ${chosen.length} adapter(s)`, value: '__done__' });
    const sel = await pick(`Adapters in ${path.basename(dir)} (toggle, then Done)`, items);
    if (sel === undefined || sel === '__done__') break;
    if (chosen.includes(sel)) chosen.splice(chosen.indexOf(sel), 1);
    else chosen.push(sel);
  }
  config.loraAdapters = chosen;
  saveConfig();
}

async function pickPort() {
  const t = await promptText(`Port (current ${config.port}):`, String(config.port),
    (x) => (/^\d+$/.test(x) && +x > 0 && +x < 65536) ? null : 'invalid port');
  if (t) { config.port = Number(t); saveConfig(); }
}

async function pickPrefillChunk() {
  const cur = Number(config.prefillChunk) || 0;
  const t = await promptText('Prefill chunk tokens (0 = server default 2048):', String(cur),
    (x) => /^\d+$/.test(x) ? null : 'must be a whole number');
  if (t !== undefined) { config.prefillChunk = Number(t); saveConfig(); }
}

async function pickAdvanced() {
  const action = await pick('Advanced', [
    { label: 'Embed host RAM', description: config.embedHost ? 'on (--embed-host)' : 'off', value: 'embed' },
    { label: 'VRAM budget', description: config.vramBudget || '(unset)', value: 'vram' },
    { label: 'KV host parking', description: config.kvHostBudget || 'off (fast)', value: 'kvh' },
    { label: 'KV disk parking', description: config.kvDisk || 'off', value: 'kvd' },
    { label: 'Prefill chunk', description: (Number(config.prefillChunk) > 0) ? `${config.prefillChunk} tokens` : 'server default', value: 'prefill' },
    { label: 'Warmup prefix', description: config.warmup === false ? 'off' : 'on', value: 'warmup' },
    { label: 'LoRA adapters', description: (config.loraAdapters || []).length ? (config.loraAdapters || []).join(', ') : (config.loraDir ? config.loraDir : '(none)'), value: 'lora' },
    { label: 'Extra args', description: config.extraArgs || '(none)', value: 'extra' },
    { label: 'Model search folders', description: (config.modelFolders || []).join(', ') || defaultModelRoots().join(', '), value: 'folders' },
    { label: 'Back', value: '__back__' },
  ], { current: null });
  if (!action || action === '__back__') return;
  if (action === 'embed') {
    config.embedHost = !config.embedHost; saveConfig();
  } else if (action === 'vram') {
    await pickVram();
  } else if (action === 'kvh') {
    await pickKvHost();
  } else if (action === 'kvd') {
    await pickKvDisk();
  } else if (action === 'prefill') {
    await pickPrefillChunk();
  } else if (action === 'warmup') {
    config.warmup = config.warmup !== false;
    if (config.warmup === false) config.warmupKey = '';
    saveConfig();
  } else if (action === 'lora') {
    await pickLora();
  } else if (action === 'extra') {
    const t = await promptText('Extra raw args:', config.extraArgs || '');
    if (t !== undefined) { config.extraArgs = t; saveConfig(); }
  } else if (action === 'folders') {
    const t = await promptText('Folders (comma-separated):', (config.modelFolders || defaultModelRoots()).join(', '));
    if (t !== undefined) {
      config.modelFolders = t.split(',').map((s) => expand(s.trim())).filter(Boolean);
      saveConfig();
    }
  }
}

// ---------------------------------------------------------------------------
// API key management
// ---------------------------------------------------------------------------

function copyToClipboard(text) {
  try {
    if (IS_WIN) {
      const r = spawnSync('clip', [], { input: text });
      return r.status === 0;
    }
    if (process.platform === 'darwin') {
      return spawnSync('pbcopy', [], { input: text }).status === 0;
    }
    // Linux: Wayland first, then X11.
    for (const [cmd, args] of [
      ['wl-copy', []],
      ['xclip', ['-selection', 'clipboard']],
      ['xsel', ['--clipboard', '--input']],
    ]) {
      if (spawnSync(cmd, args, { input: text }).status === 0) return true;
    }
    return false;
  } catch { return false; }
}

async function keyMenu() {
  const keyFile = resolveApiKey(expand(config.modelPath || ''));
  if (!keyFile) { console.error('Could not create or find an API key file.'); return; }
  let key = '';
  try { key = fs.readFileSync(keyFile, 'utf8').trim(); } catch { /* ignore */ }
  const action = await pick(`API key  (${keyFile})`, [
    { label: 'Copy key to clipboard', description: key ? key.slice(0, 8) + '…' + key.slice(-4) : '(none)', value: 'copy' },
    { label: 'Show key', description: 'print the full key', value: 'show' },
    { label: 'Regenerate key', description: 'new random sk-… key (clients must re-auth)', value: 'regen' },
    { label: 'Set custom key', value: 'set' },
    { label: 'Change key file location', description: 'move to a different path', value: 'move' },
    { label: 'Back', value: '__back__' },
  ], {});
  if (!action || action === '__back__') return;
  if (action === 'copy') {
    const ok = copyToClipboard(key);
    console.log(ok ? green('Copied to clipboard: ' + key) : key);
    return;
  }
  if (action === 'show') {
    console.log(key || '(empty key file)');
    return;
  }
  if (action === 'regen') {
    fs.writeFileSync(keyFile, 'sk-' + crypto.randomBytes(24).toString('hex') + '\n');
    copyToClipboard(fs.readFileSync(keyFile, 'utf8').trim());
    console.log(green('New key generated (and copied). Restart the server to apply.'));
    return;
  }
  if (action === 'set') {
    const t = await promptText('New API key (empty = auto-generate):', '');
    fs.writeFileSync(keyFile, (t || 'sk-' + crypto.randomBytes(24).toString('hex')) + '\n');
    console.log(green('Key set. Restart the server to apply.'));
    return;
  }
  if (action === 'move') {
    const t = await promptText('New api.key path:', config.apiKeyPath);
    if (t) {
      const np = expand(t);
      fs.mkdirSync(path.dirname(np), { recursive: true });
      try { fs.copyFileSync(keyFile, np); fs.unlinkSync(keyFile); } catch { /* leave as is */ }
      config.apiKeyPath = t; saveConfig();
      console.log(green('Key file moved to ' + np));
    }
    return;
  }
}

// ---------------------------------------------------------------------------
// chatLanguageModels.json sync (keeps VS Code Copilot pointed at the server)
// ---------------------------------------------------------------------------

// Platform-specific chatLanguageModels.json: %APPDATA% on Windows,
// ~/Library/Application Support on macOS, ~/.config on Linux.
function copilotConfigFile() {
  const home = os.homedir();
  if (IS_WIN) {
    const appData = process.env.APPDATA;
    return appData ? path.join(appData, 'Code', 'User', 'chatLanguageModels.json') : null;
  }
  if (process.platform === 'darwin') {
    return path.join(home, 'Library', 'Application Support', 'Code', 'User', 'chatLanguageModels.json');
  }
  const base = process.env.XDG_CONFIG_HOME || path.join(home, '.config');
  return path.join(base, 'Code', 'User', 'chatLanguageModels.json');
}

function syncCopilotEntry() {
  if (!config.syncCopilot) return;
  const file = copilotConfigFile();
  if (!file) return;
  try {
    const data = JSON.parse(fs.readFileSync(file, 'utf8'));
    const models = Array.isArray(data) ? data : (data.models || []);
    let changed = false;
    for (const m of models) {
      const s = JSON.stringify(m).toLowerCase();
      if (!s.includes('seppia')) continue;
      if (m.url && config.port) {
        try {
          const u = new URL(m.url);
          if (+u.port !== config.port) { u.port = String(config.port); m.url = u.toString(); changed = true; }
        } catch { /* leave url alone */ }
      }
      if (config.contextSize > 0) {
        const out = 16384;
        if (m.maxInputTokens !== config.contextSize - out) { m.maxInputTokens = config.contextSize - out; changed = true; }
        if (m.maxOutputTokens !== out) { m.maxOutputTokens = out; changed = true; }
      }
      // Keep the wire format (and its reasoningEffortFormat) in sync.
      const apiType = API_TYPES.includes(config.apiType) ? config.apiType : 'chat-completions';
      const portPort = config.port ? `:${config.port}` : '';
      const host = (m.url && new URL(m.url, 'http://x').hostname) || '127.0.0.1';
      const wantUrl = `http://${host}${portPort}${apiPath(apiType)}`;
      if (m.url !== wantUrl) { m.url = wantUrl; changed = true; }
      if (m.reasoningEffortFormat !== apiType) { m.reasoningEffortFormat = apiType; changed = true; }
    }
    for (const entry of Array.isArray(data) ? data : []) {
      if (entry && entry.name === 'Seppia' && entry.apiType !== (API_TYPES.includes(config.apiType) ? config.apiType : 'chat-completions')) {
        entry.apiType = API_TYPES.includes(config.apiType) ? config.apiType : 'chat-completions';
        changed = true;
      }
    }
    if (changed) {
      fs.writeFileSync(file, JSON.stringify(data, null, 2));
      console.log(dim('Synced VS Code chatLanguageModels.json for Seppia.'));
    }
  } catch { /* file missing or not JSON — skip silently */ }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

function showHelp() {
  console.log(`Seppi — start the Seppia server and pick a coding agent

Usage: seppi [command] [options]

Commands:
  (none)      Full flow: verify settings, start server, choose coding agent
  start       Start the server with the remembered settings
  serve       Start only the server — no settings review, no agent launch
  stop        Stop the running server
  restart     Stop + start
  status      Show what is running
  config      Open the settings picker (model, drafter, ctx, host, key…)
  models      List detected models
  ai          Launch a coding agent without touching the server
  key         Manage the API key
  logs        Show the last lines of the server log
  version     Print the version (also: -v, --version)
  help        Show this help

Options:
  --port N        Override the port for this run
  --host ADDR     Override the bind address for this run
  --drafter D     Override the drafter (mtp|dflash2|auto|none|dspark|suffix|hybrid)
  --drafter-path P  Drafter checkpoint directory (for dflash2)
  --vision V      Vision mode: auto|on|off|resident|dynamic (a PATH also works)
  --vision-path P Explicit mmproj weights file — survives mode changes
  --kv-spec S     KV quantization preset (seal2|seal3|seal4|seal42|tq3|tq4|k8v4|fp8|int8|int4|fp4|bf16)
  --kv-host B     Host-RAM KV parking budget (off|auto|8gb…) - lets KV exceed VRAM
  --kv-disk S     NVMe KV parking for warm prefixes (off|auto|DIR; default: auto)
  --reserve N     Reserve N tokens for the final answer (--thinking-answer-reserve)
  --guard G       Thinking loop guard: on|off|N (default: not passed)
  --api-type T    Copilot wire format: chat-completions|responses|messages
  --ctx N|auto|auto:CAP  Context size maximum: server fits free VRAM, never above this
  --model PATH    Override the model path
  --vram-budget S Override VRAM cap (size like 12gb, or auto)
  --lora P[=:SCALE]  Add a LoRA adapter (repeatable; GGUF or Safetensors)
  --lora-dir P    Scan a folder for LoRA adapters
  -y, --yes       Skip settings review; start with remembered settings
  -q, --quiet     Do not launch a coding agent afterwards
  --dry-run       Print the exact seppia command and exit without starting`);
}

// --vision accepts a mode or (for compatibility) a bare mmproj path.
function setVisionValue(v) {
  if (VISION_MODES.has(v)) config.vision = v;
  else if (v) config.visionPath = expand(v);
}

function applyFlags(argv) {
  const out = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--port') config.port = Number(argv[++i]) || config.port;
    else if (a === '--host') config.host = argv[++i] ?? '';
    else if (a === '--drafter') config.drafter = argv[++i] || config.drafter;
    else if (a === '--drafter-path') config.drafterPath = expand(argv[++i] || config.drafterPath);
    else if (a === '--vision') setVisionValue(argv[++i] || config.vision);
    else if (a.startsWith('--vision=')) setVisionValue(a.slice('--vision='.length));
    else if (a === '--vision-path' || a.startsWith('--vision-path=')) {
      const v = a.startsWith('--vision-path=') ? a.slice('--vision-path='.length) : (argv[++i] || '');
      if (v) config.visionPath = expand(v);
    }
    else if (a === '--no-vision') config.vision = 'off';
    else if (a === '--vram-budget') config.vramBudget = (argv[++i] || '').trim();
    else if (a.startsWith('--vram-budget=')) config.vramBudget = a.slice('--vram-budget='.length).trim();
    else if (a === '--lora') {
      const v = expand(argv[++i] || '');
      if (v && !config.loraAdapters.includes(v)) config.loraAdapters.push(v);
    } else if (a.startsWith('--lora=')) {
      const v = expand(a.slice('--lora='.length));
      if (v && !config.loraAdapters.includes(v)) config.loraAdapters.push(v);
    } else if (a === '--lora-dir' || a.startsWith('--lora-dir=')) {
      const d = a.startsWith('--lora-dir=') ? a.slice('--lora-dir='.length) : expand(argv[++i] || '');
      if (d) {
        config.loraDir = d;
        for (const f of listLoraAdapters(d)) if (!config.loraAdapters.includes(f)) config.loraAdapters.push(f);
      }
    } else if (a === '--kv-spec') config.quant = `kv=${(argv[++i] || '').trim()}`;
    else if (a === '--kv-host') config.kvHostBudget = (argv[++i] || '').trim();
    else if (a === '--kv-disk') config.kvDisk = (argv[++i] || '').trim();
    else if (a === '--reserve') config.thinkingReserve = Number(argv[++i]) || 0;
    else if (a === '--guard') config.thinkingGuard = String(argv[++i] || '').trim();
    else if (a === '--api-type') config.apiType = (argv[++i] || '').trim() || config.apiType;
    else if (a === '--ctx') {
      // N, auto, or auto:CAP — the cap form stores the cap; all map to contextSize.
      const v = String(argv[++i] ?? '');
      config.contextSize = v.startsWith('auto:') ? (Number(v.slice(5)) || 0) : (Number(v) || 0);
    }
    else if (a === '--model') config.modelPath = argv[++i] || config.modelPath;
    else if (a === '--dry-run' || a === '-n') DRY_RUN = true;
    else out.push(a);
  }
  saveConfig();
  return out;
}

async function cmdConfig() {
  for (;;) {
    const action = await pick('Seppi settings', [
      { label: 'Model', description: config.modelPath ? path.basename(path.dirname(expand(config.modelPath))) : '(not set)', value: 'model' },
      { label: 'Drafter', description: config.drafter, value: 'drafter' },
      { label: 'Context size maximum', description: config.contextSize === 0 ? 'auto' : fmtCtx(config.contextSize), value: 'ctx' },
      { label: 'Host', description: config.host || '(server default)', value: 'host' },
      { label: 'Port', description: String(config.port), value: 'port' },
      {
        label: 'Vision',
        description: `${config.vision || 'auto (server default)'} · ${config.visionPath ? path.basename(config.visionPath) : 'no weights file'}`,
        value: 'vision',
      },
      { label: 'KV cache', description: config.quant || '(profile default)', value: 'kv' },
      {
        label: 'Answer reserve',
        description: config.thinkingReserve > 0 ? `${config.thinkingReserve} tokens` : 'off',
        value: 'reserve',
      },
      {
        label: 'Thinking loop guard',
        description: config.thinkingGuard || 'default (not passed)',
        value: 'guard',
      },
      { label: 'Copilot API type', description: config.apiType, value: 'apitype' },
      { label: 'API key…', value: 'key' },
      {
        label: 'Stop server when the agent exits',
        description: config.killServerOnExit ? 'on' : 'off (server keeps running)',
        value: 'onexit',
      },
      { label: 'Advanced…', value: 'advanced' },
      { label: 'Done', value: '__done__' },
    ], {});
    if (!action || action === '__done__') return;
    if (action === 'model') await pickModel();
    else if (action === 'drafter') await pickDrafter();
    else if (action === 'ctx') await pickCtx();
    else if (action === 'host') await pickHost();
    else if (action === 'port') await pickPort();
    else if (action === 'vision') await pickVision();
    else if (action === 'kv') await pickKv();
    else if (action === 'reserve') await pickReserve();
    else if (action === 'guard') await pickGuard();
    else if (action === 'apitype') await pickApiType();
    else if (action === 'key') await keyMenu();
    else if (action === 'onexit') { config.killServerOnExit = !config.killServerOnExit; saveConfig(); }
    else if (action === 'advanced') await pickAdvanced();
  }
}

async function cmdStatus() {
  const up = await probeServer();
  console.log(up
    ? green(`Seppia server is running on http://127.0.0.1:${config.port}`)
    : yellow(`No server on port ${config.port}.`));
}

// `seppi serve` — server only: no settings review, no agent launch. Starts the
// server (recovering from VRAM refusals like the normal flow), then follows the
// log until Ctrl-C. The server itself is detached and keeps running.
async function cmdServe() {
  const ok = await startServer();
  if (!ok || DRY_RUN) { if (!ok) process.exitCode = 1; return; }
  const model = expand(config.modelPath);
  const exe = findSeppiaExe() || 'seppia';
  let outcome = '';
  for (let i = 0; i < 3; i++) {
    outcome = await watchStartup();
    if (outcome === 'retry') continue;
    break;
  }
  if (outcome === 'ready') await warmupServer(model, exe);
  if (outcome === 'dismissed') {
    console.log(yellow('No context fits this GPU — server not running.'));
    process.exitCode = 1;
    return;
  }
  if (outcome === 'timeout') console.log(yellow('No health check within 3 minutes — following the log anyway.'));
  console.log(green(`Serving on http://127.0.0.1:${config.port} — Ctrl-C stops following, not the server.`));
  followLog();
}

// Print new log lines until Ctrl-C, which only ends the tail.
function followLog() {
  let pos = 0;
  try { pos = fs.statSync(LOG_FILE).size; } catch { /* not created yet */ }
  let crashHandled = false;
  const stop = () => {
    clearInterval(timer);
    console.log(dim('\nStopped following — the server keeps running. `seppi stop` shuts it down.'));
    process.exit(0);
  };
  process.on('SIGINT', stop);
  const timer = setInterval(() => {
    try {
      const size = fs.statSync(LOG_FILE).size;
      if (size < pos) pos = 0; // truncated/rotated
      if (size === pos) return;
      const fd = fs.openSync(LOG_FILE, 'r');
      try {
        const buf = Buffer.alloc(size - pos);
        fs.readSync(fd, buf, 0, buf.length, pos);
        pos = size;
        const text = buf.toString('utf8');
        process.stdout.write(text);
        // A mid-generation cudaErrorIllegalAddress kills the server while we
        // watch: offer the degraded restart right here instead of leaving a
        // dead port behind.
        if (!crashHandled && GPU_CRASH_RE.test(text)) {
          crashHandled = true;
          void handleGpuCrash();
        }
      } finally { fs.closeSync(fd); }
    } catch { /* log not ready yet */ }
  }, 1000);
}

async function main() {
  loadConfig();
  const argv = process.argv.slice(2);
  const cmd = argv[0];

  if (cmd === '-v' || cmd === '-version' || cmd === '--version' || cmd === '--ver') {
    console.log('seppi ' + VERSION);
    return;
  }

  const known = new Set(['start', 'serve', 'stop', 'restart', 'status', 'config', 'models', 'ai', 'key', 'logs', 'help', '--help', '-h', 'version']);
  let sub = known.has(cmd) ? cmd : '';
  const rest = sub ? argv.slice(1) : argv;
  const flags = applyFlags(rest);
  const yes = flags.includes('-y') || flags.includes('--yes');
  const quiet = flags.includes('-q') || flags.includes('--quiet');

  switch (sub) {
    case 'help': case '--help': case '-h': showHelp(); return;
    case 'version': console.log('seppi ' + VERSION); return;
    case 'status': return cmdStatus();
    case 'stop': return stopServer();
    case 'restart': await stopServer(); await new Promise((r) => setTimeout(r, 1500)); sub = 'start'; break;
    case 'config': return cmdConfig();
    case 'key': return keyMenu();
    case 'logs': return tailLog();
    case 'models': {
      const models = listModels();
      if (!models.length) { console.log('No models found.'); return; }
      models.forEach((m) => console.log(`${m.label}  ${dim(m.path)}`));
      return;
    }
    case 'serve': return cmdServe();
    case 'ai': return launchAiCli();
    case 'start': break; // fall through to the default flow below
    default: break;      // no subcommand: full interactive flow
  }

  // --- default flow -------------------------------------------------------
  if (!DRY_RUN && await probeServer()) {
    return serverControlMenu(quiet);
  }

  if (!yes && isTTY && !sub) {
    // Show the remembered setup and let the user tweak before starting.
    const models = listModels();
    const modelName = config.modelPath ? path.basename(path.dirname(expand(config.modelPath))) : (models[0]?.label ?? '(none)');
    const action = await pick('Ready to start Seppia', [
      {
        label: 'Start with current setup',
        description: `model=${modelName}  drafter=${config.drafter}  ctx-max=${ctxSpec(config.contextSize)}  port=${config.port}  host=${config.host || '(default)'}`,
        value: 'go',
      },
      { label: 'Change settings…', value: 'config' },
      { label: 'Exit', value: 'quit' },
    ], {});
    if (!action || action === 'quit') return;
    if (action === 'config') {
      await cmdConfig();
      return main(); // re-enter after changes
    }
  }

  const ok = await startServer();
  if (!ok) process.exitCode = 1;
  syncCopilotEntry();
  if (!ok || quiet || DRY_RUN) return;
  // Wait until the server actually answers (or catch a VRAM refusal and offer
  // a fitting restart), then hand the terminal to the agent right away — the
  // warm KV prefix parks in the background so turn 1 restores instead of
  // prefilling (its outcome is reported once the agent exits).
  const model = expand(config.modelPath);
  const exe = findSeppiaExe() || 'seppia';
  let warmup = null; // runs in the background; reported after the agent exits
  for (let i = 0; i < 3; i++) {
    const outcome = await watchStartup();
    if (outcome === 'retry') continue;
    if (outcome === 'ready') { warmup = warmupServer(model, exe); break; }
    // Never hand a dead server to the agent: say why and stop.
    if (outcome === 'timeout') {
      console.log(yellow('Server did not come up within 3 minutes — check `seppi logs`.'));
    }
    process.exitCode = 1;
    return;
  }
  await launchAiCli();
  if (warmup) {
    const result = await warmup;
    if (result === 'ok') console.log(green('Warmup done.'));
    if (result === 'failed') console.log(yellow('Warmup failed (non-fatal) — first responses will be slower.'));
  }
}

// Shown when the server is already answering: stop / restart / cli / logs.
async function serverControlMenu(quiet) {
  console.log(green(`Seppia server is already running on http://127.0.0.1:${config.port}`));
  syncCopilotEntry();
  for (;;) {
    const action = await pick('Server controls', [
      { label: 'Launch coding agent', description: `server stops when the agent exits: ${config.killServerOnExit ? 'yes' : 'no'}`, value: 'cli' },
      { label: 'Adjust settings & restart', description: 'change context size, drafter, … and apply to the running server', value: 'adjust' },
      { label: 'Restart server', description: 'stop and start again with current settings', value: 'restart' },
      { label: 'Stop server', description: 'shut it down and exit', value: 'stop' },
      { label: 'Show recent logs', value: 'logs' },
      { label: 'Settings…', value: 'config' },
      { label: 'Exit (leave server running)', value: 'exit' },
    ], {});
    if (!action || action === 'exit') return;
    if (action === 'cli') {
      if (quiet) return;
      await launchAiCli(); // stops the server on exit when configured
      return;
    }
    if (action === 'adjust') {
      await cmdConfig();
      const apply = await pick('Apply changes', [
        { label: 'Restart server now', description: 'briefly drops connections, then reloading with the new settings', value: 'restart' },
        { label: 'Not now', description: 'settings are saved; restart later', value: 'later' },
      ], {});
      if (apply === 'restart') {
        await stopServer();
        await new Promise((r) => setTimeout(r, 1500));
        const ok = await startServer();
        if (ok) {
          syncCopilotEntry();
          console.log(green('Server restarted with the new settings — your agent session reconnects automatically.'));
        } else {
          process.exitCode = 1;
        }
      }
      continue; // back to the control menu
    }
    if (action === 'restart') {
      await stopServer();
      await new Promise((r) => setTimeout(r, 1500));
      const ok = await startServer();
      if (!ok) { process.exitCode = 1; return; }
      syncCopilotEntry();
      if (quiet) return;
      await launchAiCli();
      return;
    }
    if (action === 'stop') {
      await stopServer();
      return;
    }
    if (action === 'logs') { tailLog(); }
    if (action === 'config') { await cmdConfig(); }
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});