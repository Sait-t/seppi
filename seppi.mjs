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
import https from 'node:https';
import { spawn, spawnSync, execFile } from 'node:child_process';
import readline from 'node:readline';

const IS_WIN = process.platform === 'win32';
// Shown by `seppi -v`. build-exe.mjs injects PKG_VERSION (from package.json)
// at bundle time, so the exe can never drift from package.json.
const VERSION = typeof PKG_VERSION !== 'undefined' ? PKG_VERSION : '1.10.8';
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
  // '' = omit --quant and let the seppia profile decide (v0.8.3 defaults KV to
  // fp8-class on sm_89+). Saved configs keep whatever the user picked before.
  quant: '',
  embedHost: 'on', // 'auto' | 'on' | 'off' — BF16 embedding table placement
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
  visionDirs: [],      // folders scanned for mmproj weights — dropdown lists only these
  visionQuant: '',
  vramBudget: '',
  // Host-RAM KV parking budget (--kv-host-budget). '' = off (fast path);
  // 'auto' or a size like '8gb' lets the KV cache exceed VRAM over PCIe.
  kvHostBudget: '',
  // NVMe KV parking (--kv-disk). Omitting the flag does NOT disable parking —
  // the engine defaults to auto — so 'off' is a real value passed through.
  // Warmup parks the warm prefix on disk, so 'off' also makes warmup's park
  // step fail. '' is legacy (<= 1.10.2 menu 'off') and migrates to 'off'.
  kvDisk: 'auto',
  // Tokens per prefill chunk (--prefill-chunk). A single image must fit in one
  // chunk; the server default (2048) is below the --image-max-tokens gate
  // (4096), so bigger screenshots die in plan::validate. 0 = omit (server default).
  prefillChunk: 4096,
  // Park the agent's warm prefix on NVMe when seppi starts (entry warmup —
  // before the server, since warmup needs exclusive GPU). false disables it.
  warmup: true,
  // LoRA: loraAdapters is the enabled list (the only thing passed to the
  // engine as --lora, each entry may carry a :scale suffix, e.g.
  // C:\models\adapters\mylora.gguf:0.8); loraDir is just the folder the
  // picker scans and remembers.
  loraDir: '',
  loraAdapters: [],
  extraArgs: '',
  // v0.8.3 engine tuning (''/0 = omit the flag):
  spillMode: '',      // spilled-MoE execution: auto | hybrid | gpu
  moeHostBudget: '',  // MoE expert bytes pinned in host RAM: '' omit | auto | off | size
  draftTokens: 0,     // speculative draft tokens per round
  minConfidence: '',  // min draft confidence (0..1)
  pleIo: '',          // PLE table IO: auto | ram | mmap | direct ('' = server auto)
  pleCache: '',       // PLE host-RAM cache (--ple-cache): '' omit | auto | off | size
  pleSizeMiB: 0,      // learned: PLE table size in MiB (parsed from server.log)
  kvGrow: true,       // false passes --no-kv-grow (elastic KV growth)
  // Multi-model serving (seppia >= 0.8.3): path to a models.ini preset; '' =
  // single-model mode (positional MODEL).
  modelsPreset: '',
  maxLoadedModels: 1, // --max-loaded-models (omitted when <= 1)
  queueTimeoutS: 600, // cold-swap headroom for --queue-timeout-s (preset mode)
  cudaVariant: '',    // `seppi update` override: cu134 | cu128 ('' = auto)
  apiKeyPath: path.join(CONFIG_DIR, 'api.key'),
  lastCli: 'copilot',
  killServerOnExit: true,
  // Name of the config preset the current setup came from ('' = manual).
  activePreset: '',
};

const VISION_MODES = new Set(['', 'auto', 'on', 'off', 'resident', 'dynamic']);

let config = { ...DEFAULTS };

function loadConfig() {
  try {
    const raw = JSON.parse(fs.readFileSync(CONFIG_FILE, 'utf8'));
    config = { ...DEFAULTS, ...raw };
    if (!config.apiKeyPath) config.apiKeyPath = DEFAULTS.apiKeyPath;
    // <= 1.8.x stored embedHost as a boolean; it is now 'auto'|'on'|'off'.
    if (config.embedHost === true) config.embedHost = 'on';
    else if (config.embedHost === false) config.embedHost = 'off';
    // <= 1.10.2 stored the menu's 'off' as '' and omitted --kv-disk, which the
    // engine reads as auto (parking ON). Migrate the intent to the real value.
    if (config.kvDisk === '') config.kvDisk = 'off';
    // <= 1.7.3 stored the vision mode and the mmproj path in one field, so
    // picking a mode wiped the path (and vice versa). Split them apart.
    if (config.vision && !VISION_MODES.has(config.vision)) {
      config.visionPath = config.visionPath || config.vision;
      config.vision = '';
    }
    // <= 1.10.6 stored a single vision folder; it is now a list.
    if (config.visionDir) {
      config.visionDirs = [expand(String(config.visionDir))];
      delete config.visionDir;
    }
    // <= 1.10.8 passed every adapter found in loraDir PLUS the loraAdapters
    // list — duplicates when both covered the same file, and no way to switch
    // one off. loraAdapters is now the single source of truth; seed it from
    // loraDir once so existing setups keep running the adapters they had.
    if ((!config.loraAdapters || !config.loraAdapters.length) && config.loraDir) {
      const dir = expand(String(config.loraDir));
      try { if (fs.existsSync(dir)) config.loraAdapters = listLoraAdapters(dir); } catch { /* ignore */ }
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
const red = (s) => color('31', s);
const magenta = (s) => color('35', s);
// Per-item label colors for pick() entries (it.color).
const ITEM_COLORS = { green, yellow, cyan, red, magenta };

function clearLine() { if (isTTY) process.stdout.write('\r\x1b[2K'); }

// Last cursor position per menu title: re-entering a menu (e.g. after Ctrl-C
// in a submenu) restores where the user left off instead of jumping to top.
const menuCursors = new Map();
// Screen rows consumed by the most recent interactive frame (menu or prompt),
// so the next pick() erases exactly that region instead of clearing the screen.
let lastFrameRows = 0;

// Set while a menu is open: async state changes (version probes, warmup
// completions) call pokeUi() so the frame repaints without a keypress.
let uiRedraw = null;
function pokeUi() { if (uiRedraw) uiRedraw(); }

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
  // Erase exactly the previous menu frame (if any) — the terminal above it
  // (shell output, logs, scrollback) is never touched.
  if (lastFrameRows > 0) process.stdout.write(`\x1b[${lastFrameRows}F\x1b[J`);

  const shownItems = () => {
    const base = items.filter((it) => it.value !== 'skip');
    if (!filter) return base;
    const f = filter.toLowerCase();
    return base.filter((it) => `${it.label} ${it.description || ''}`.toLowerCase().includes(f));
  };
  const baseList = items.filter((it) => it.value !== 'skip');
  // Open at the user's current selection when the caller knows it, else at
  // the remembered cursor for this menu, else the top.
  {
    const ci = current === undefined || current === null ? -1
      : baseList.findIndex((it) => it.value === current && it.enabled !== false);
    if (ci >= 0) cursor = ci;
    else if (menuCursors.has(title)) cursor = Math.max(0, Number(menuCursors.get(title)) || 0);
  }
  const rememberCursor = (item) => {
    const bi = baseList.indexOf(item);
    if (bi >= 0) menuCursors.set(title, bi);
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

  // Viewport scroll: only the items that fit on screen are drawn; ↑/↓ move
  // through the rest, so the top and bottom of long menus stay reachable.
  let top = 0;
  const render = () => {
    if (drawableRows) process.stdout.write(`\x1b[${drawableRows}F`);
    const shown = shownItems();
    cursor = Math.max(0, Math.min(cursor, Math.max(0, shown.length - 1)));
    const termRows = process.stdout.rows || 24;
    const avail = Math.max(1, termRows - 2 - (opts.footer ? 1 : 0)); // title + margin
    let cap = avail;
    if (top > 0) cap -= 1;                    // "▲ more above" indicator row
    if (shown.length > top + cap) cap -= 1;  // "▼ more below" indicator row
    cap = Math.max(1, cap);
    if (cursor < top) top = cursor;
    if (cursor >= top + cap) top = cursor - cap + 1;
    top = Math.max(0, Math.min(top, Math.max(0, shown.length - 1)));
    const lines = [];
    lines.push(cyan(title) + (filter ? dim(`  (filter: ${filter})`) : dim('  type to filter, ↑/↓ move, Tab/Enter pick')));
    if (!shown.length) lines.push(dim('  no matches — press Esc to clear the filter'));
    if (top > 0) lines.push(dim(`  ▲ ${top} more above`));
    for (let r = top; r < Math.min(shown.length, top + cap); r++) {
      const it = shown[r];
      const disabled = it.enabled === false;
      const active = r === cursor;
      let mark;
      if (disabled) mark = '  ' + dim('·');
      else mark = active ? green('❯ ') : '  ';
      const check = it.value === current && !disabled ? yellow(' ●') : '';
      const desc = it.description ? (disabled ? dim(`  not installed`) : dim(`  ${it.description}`)) : '';
      const cf = ITEM_COLORS[it.color];
      const label = disabled ? dim(it.label) : (cf ? cf(it.label) : it.label);
      lines.push(`${mark}${label}${desc}${check}`);
    }
    const belowCount = shown.length - top - cap;
    if (belowCount > 0) lines.push(dim(`  ▼ ${belowCount} more below`));
    if (opts.footer) lines.push(dim(`  ${opts.footer}`));
    // Erase from the block start down (wrapped rows included), then redraw.
    const rows = lines.reduce((n, l) => n + screenRows(l), 0);
    process.stdout.write('\x1b[J\n' + lines.join('\n') + '\n');
    drawableRows = rows + 1;
    // rows content + leading newline + the newline done() emits: what the
    // next pick() moves over and erases to replace this frame in place.
    lastFrameRows = rows + 2;
  };

  // Warmup ticker: a self-updating footer bar while the entry warmup runs —
  // menus only redraw on keypress otherwise, so the bar would look frozen.
  // Removes itself on the first tick after the job finishes.
  let warmIv = null;
  if (isTTY && warmupJob) {
    const prevFooter = opts.footer;
    const BAR = 20;
    const tick = () => {
      if (!warmupJob) {
        if (warmIv) { clearInterval(warmIv); warmIv = null; }
        opts.footer = prevFooter;
        render();
        return;
      }
      const el = (Date.now() - warmupJob.startedAt) / 1000;
      const pct = Math.min(99, Math.round(100 * (1 - Math.exp(-el / 40))));
      const filled = Math.round((pct / 100) * BAR);
      const bar = `warmup ${'█'.repeat(filled)}${'░'.repeat(BAR - filled)} ${String(pct).padStart(3)}% · ${Math.round(el)}s`;
      opts.footer = prevFooter ? `${prevFooter} · ${bar}` : bar;
      render();
    };
    warmIv = setInterval(tick, 400);
    tick();
  }

  uiRedraw = render; // async probe results repaint this frame without a keypress
  return new Promise((resolve) => {
    ensureKeypress();
    process.stdin.setRawMode(true);
    process.stdin.resume();
    const done = (v) => {
      if (warmIv) clearInterval(warmIv);
      uiRedraw = null;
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
      if (key.ctrl && key.name === 'c') {
        const shown = shownItems();
        if (shown[cursor]) rememberCursor(shown[cursor]);
        done(opts.cancelValue);
        return;
      }
      if (key.name === 'up') { cursor = nextEnabled(cursor, -1); render(); return; }
      if (key.name === 'down') { cursor = nextEnabled(cursor, 1); render(); return; }
      if (key.name === 'return' || key.name === 'enter' || key.name === 'tab') {
        const shown = shownItems();
        const item = shown[cursor];
        if (item && item.enabled !== false) { rememberCursor(item); done(item.value); }
        return;
      }
      if (key.name === 'escape') { filter = ''; cursor = 0; render(); return; }
      // F2 on the highlighted item (e.g. rename a preset) — the handler gets
      // the item and a redraw function; the menu keeps running afterwards.
      if (key.name === 'f2' && typeof opts.f2 === 'function') {
        const shown = shownItems();
        const item = shown[cursor];
        if (item) void Promise.resolve(opts.f2(item, render)).then(render);
        return;
      }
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
      lastFrameRows = 2; // one line + trailing newline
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

// Weights living directly in a folder: first non-shard .gguf, or model.safetensors.
function scanModelFiles(dir) {
  let gguf = null;
  let safetensors = false;
  let entries;
  try { entries = fs.readdirSync(dir, { withFileTypes:true }); } catch { return { gguf, safetensors }; }
  for (const s of entries) {
    if (!s.isFile()) continue;
    if (/\.gguf$/i.test(s.name) && !/^mmproj/i.test(s.name) && !/-0000[2-9]-of-/.test(s.name)) gguf = s.name;
    if (/^model\.safetensors$/i.test(s.name)) safetensors = true;
  }
  return { gguf, safetensors };
}

function listModels() {
  const roots = config.modelFolders && config.modelFolders.length
    ? config.modelFolders
    : defaultModelRoots();
  const rootPaths = roots.map((r) => path.resolve(expand(r)).toLowerCase());
  const models = [];
  const seen = new Set();
  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    let entries;
    try { entries = fs.readdirSync(root, { withFileTypes: true }); } catch { continue; }
    for (const e of entries) {
      if (!e.isDirectory() || e.name.startsWith('.') || seen.has(path.join(root, e.name).toLowerCase())) continue;
      const dir = path.join(root, e.name);
      // A folder that is itself one of the scan roots holds models, it isn't
      // one — its entries get picked up when that root is scanned.
      if (rootPaths.includes(path.resolve(dir).toLowerCase())) continue;
      // Adapter shelves (the LoRA folder, or any folder of *-LoRA.gguf files)
      // are not models — they belong to the LoRA picker, not the model list.
      if (isLoraShelf(dir)) continue;
      let found = scanModelFiles(dir);
      let fileDir = dir;
      if (!found.gguf && !found.safetensors) {
        // HF layout: weights may sit one level down (Models\<name>\<QUANT>\*.gguf).
        // Only a folder with exactly ONE weight-bearing subfolder is such a repo;
        // more means it's a container of models, none means nothing servable.
        let subs = [];
        try {
          subs = fs.readdirSync(dir, { withFileTypes: true })
            .filter((s) => s.isDirectory() && !s.name.startsWith('.') && !/dflash/i.test(s.name))
            .map((s) => path.join(dir, s.name));
        } catch { /* unreadable */ }
        const hits = [];
        for (const sub of subs) {
          const f = scanModelFiles(sub);
          if (f.gguf || f.safetensors) hits.push({ sub, f });
        }
        if (hits.length === 1) { found = hits[0].f; fileDir = hits[0].sub; }
      }
      if (found.gguf) {
        seen.add(dir.toLowerCase());
        models.push({ label: e.name, path: path.join(fileDir, found.gguf), root: dir });
      } else if (found.safetensors && !/dflash/i.test(e.name)) {
        // Drafters (e.g. Qwen4-35B-A3B-Dflash2) are weights for --drafter-path,
        // not servable models — keep them out of the model lists.
        seen.add(dir.toLowerCase());
        models.push({ label: e.name, path: fileDir, root: dir });
      }
    }
  }
  return models;
}

// A folder counts as drafter weights when it directly holds one of these.
function hasDrafterWeights(dir) {
  for (const f of ['model.safetensors', 'consolidated.safetensors']) {
    try { if (fs.existsSync(path.join(dir, f))) return true; } catch { /* ignore */ }
  }
  return false;
}

function findDrafterPath(modelPath) {
  // An explicit drafter path (config) always wins.
  const configured = String(config.drafterPath || '').trim();
  if (configured) {
    const p = configured.replace(/^~(?=[\\/]|$)/, os.homedir());
    try {
      if (hasDrafterWeights(path.resolve(p))) return path.resolve(p);
    } catch { /* ignore */ }
  }
  const dir = fs.existsSync(modelPath) && fs.statSync(modelPath).isDirectory()
    ? modelPath : path.dirname(modelPath);

  // Seppia's own conventions: <MODEL>/dflash2 and <MODEL>-DFlash2 next to it.
  for (const c of [path.join(dir, 'dflash2'), `${dir}-DFlash2`, `${dir}-dflash2`]) {
    if (hasDrafterWeights(c)) return c;
  }

  // No exact-name match? Any folder whose name mentions dflash and that holds
  // weights counts, whatever the prefix — a model dir "Swift-X" pairs with a
  // drafter named "X-Dflash2" just fine. Search breadth-first from the model
  // dir: its own subfolders first (up to 2 deep, closest match wins), then
  // each ancestor up to 3 levels, so a drafter nested inside the model folder
  // or kept beside a nested root is found without exact-name luck.
  let level = [dir];
  for (let depth = 0; depth < 2; depth++) {
    const next = [];
    for (const cur of level) {
      let entries;
      try { entries = fs.readdirSync(cur, { withFileTypes: true }); } catch { continue; }
      for (const e of entries) {
        if (!e.isDirectory() || e.name.startsWith('.')) continue;
        const full = path.join(cur, e.name);
        if (/dflash/i.test(e.name) && hasDrafterWeights(full)) return full;
        next.push(full);
      }
    }
    level = next;
    if (!level.length) break;
  }
  let cur = path.dirname(dir);
  for (let up = 0; up <= 3; up++) {
    let entries;
    try { entries = fs.readdirSync(cur, { withFileTypes: true }); } catch { break; }
    for (const e of entries) {
      if (!e.isDirectory() || e.name.startsWith('.') || !/dflash/i.test(e.name)) continue;
      const cand = path.join(cur, e.name);
      if (hasDrafterWeights(cand)) return cand;
    }
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }

  // Last resort: nothing dflash-named anywhere. A single direct subfolder of
  // the model dir holding HF weights (and no .gguf) is almost certainly the
  // drafter, whatever it's called.
  try {
    const subs = fs.readdirSync(dir, { withFileTypes: true })
      .filter((s) => s.isDirectory() && !s.name.startsWith('.'))
      .map((s) => path.join(dir, s.name))
      .filter((s) => hasDrafterWeights(s) && !fs.readdirSync(s).some((f) => /\.gguf$/i.test(f)));
    if (subs.length === 1) return subs[0];
  } catch { /* unreadable */ }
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

// Adapter entries may carry a :scale suffix (mylora.gguf:0.8). Split it off so
// display and dedupe compare the file, not the scale. Drive letters are safe:
// 'C:\...' has no digit right after the colon.
function loraSplitScale(entry) {
  const m = /^(.*?):(\d+(?:\.\d+)?)$/.exec(String(entry).trim());
  return m ? { path: m[1], scale: m[2] } : { path: String(entry).trim(), scale: '' };
}

// Dedupe key for adapter entries — case-insensitive on Windows only.
function loraDedupeKey(entry) {
  let k = loraSplitScale(entry).path.replace(/\//g, '\\');
  if (process.platform === 'win32') k = k.toLowerCase();
  return k;
}

// The enabled adapters as flat --lora args. loraAdapters is the single source
// of truth (loraDir is only the folder the picker scans); duplicates collapse.
function loraArgs() {
  const out = [];
  const seen = new Set();
  for (const entry of config.loraAdapters || []) {
    const p = expand(String(entry).trim());
    if (!p) continue;
    const key = loraDedupeKey(p);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push('--lora', p);
  }
  return out;
}

// One-line summary of the enabled adapters for menu descriptions.
function loraSummary() {
  const list = (config.loraAdapters || []).map((s) => String(s).trim()).filter(Boolean);
  if (!list.length) return '(none)';
  const names = list.map((p) => path.basename(loraSplitScale(p).path));
  if (names.length <= 2) return names.join(', ');
  return `${names.length} adapters: ${names.slice(0, 2).join(', ')}…`;
}

// True when a directory is an adapter shelf, not a model: it IS the configured
// loraDir, or every .gguf in it is named like an adapter (…-LoRA.gguf). Keeps
// shelves out of the model picker and the models.ini preset generator.
function isLoraShelf(dir) {
  const loraDir = expand(String(config.loraDir || ''));
  if (loraDir) {
    const norm = (p) => (process.platform === 'win32' ? path.resolve(p).toLowerCase() : path.resolve(p));
    try { if (norm(loraDir) === norm(dir)) return true; } catch { /* ignore */ }
  }
  let ggufs = [];
  try { ggufs = fs.readdirSync(dir).filter((f) => /\.gguf$/i.test(f)); } catch { return false; }
  return ggufs.length > 0 && ggufs.every((f) => /lora/i.test(f));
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

// A single failed probe can be a busy machine rather than a dead server —
// retry a few times before concluding "down". Used wherever one verdict
// decides whether to start a second server (the watch loop keeps its fast
// single probe and polls every cycle).
async function probeServerRetry(attempts = 3, timeoutMs = 1000) {
  for (let i = 0; i < attempts; i++) {
    if (await probeServer(timeoutMs)) return true;
    await new Promise((r) => setTimeout(r, 250));
  }
  return false;
}

// Tower quant lives in the vision setting, not the global quant spec; older
// configs kept it as a vision= component of quant, so fall back to that.
function visionQuantSpec() {
  const q = String(config.visionQuant || '').trim().toLowerCase();
  if (q) return q;
  const m = /vision=([a-z0-9]+)/i.exec(String(config.quant || ''));
  return m ? m[1].toLowerCase() : '';
}

// Quant spec as passed to the engine: global spec minus any vision= component,
// plus the vision-section tower quant.
function effectiveQuant() {
  const base = String(config.quant || '')
    .split(',').filter((p) => !/^vision=/i.test(p.trim())).join(',');
  const vq = visionQuantSpec();
  return vq ? (base ? `${base},vision=${vq}` : `vision=${vq}`) : base;
}

// mmproj weight files for the vision menu: only the folders the user listed
// (flat + one level of subdirs) — stale mmproj files from other model folders
// must not leak into the dropdown.
function listVisionCandidates() {
  const out = [];
  const seen = new Set();
  const add = (p) => { if (!seen.has(p)) { seen.add(p); out.push(p); } };
  const scan = (dir, nested) => {
    let entries;
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const e of entries) {
      const p = path.join(dir, e.name);
      if (e.isFile() && /^mmproj.*\.(gguf|safetensors)$/i.test(e.name)) add(p);
      else if (e.isDirectory() && nested) {
        try {
          for (const f of fs.readdirSync(p)) {
            if (/^mmproj.*\.(gguf|safetensors)$/i.test(f)) add(path.join(p, f));
          }
        } catch { /* unreadable subdir */ }
      }
    }
  };
  for (const vd of Array.isArray(config.visionDirs) ? config.visionDirs : []) {
    const p = expand(String(vd || '').trim());
    if (p && fs.existsSync(p)) scan(p, true);
  }
  return out;
}

// mmproj weights: explicit setting first, then the candidate scan. An explicit
// setting that is a DIRECTORY resolves to the mmproj file inside — the engine
// takes weight files only ("no safetensors weights found" otherwise).
function detectVisionWeights() {
  const cur = expand(String(config.visionPath || '').trim());
  if (cur) {
    try {
      if (fs.statSync(cur).isDirectory()) {
        const hits = [];
        for (const e of fs.readdirSync(cur, { withFileTypes: true })) {
          if (e.isFile() && /^mmproj.*\.(gguf|safetensors)$/i.test(e.name)) hits.push(path.join(cur, e.name));
          else if (e.isDirectory()) {
            try {
              for (const f of fs.readdirSync(path.join(cur, e.name))) {
                if (/^mmproj.*\.(gguf|safetensors)$/i.test(f)) hits.push(path.join(cur, e.name, f));
              }
            } catch { /* unreadable subdir */ }
          }
        }
        if (hits.length) return hits.sort()[0];
      }
    } catch { /* not a dir / missing */ }
    return cur;
  }
  const cands = listVisionCandidates();
  return cands.length ? cands[0] : '';
}

// Auto VRAM cap: when vramBudget is unset, derive it from currently free VRAM
// minus reserves — the vision tower peak (mode + quant aware), CUDA context &
// workspace (~0.9 GiB), and desktop churn (~0.5 GiB). KV auto-fit then fills
// up to the cap while the vision tower's share is guaranteed reserved.
function calcVramBudget() {
  try {
    const r = spawnSync('nvidia-smi', ['--query-gpu=memory.free', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', timeout: 5000 });
    const freeMiB = parseInt(String(r.stdout || '').trim().split(/\r?\n/)[0], 10);
    if (!Number.isFinite(freeMiB)) return '';
    let reserveMiB = 1000;
    const vm = String(config.vision || '').trim().toLowerCase();
    if (vm !== 'off') {
      const fmt = visionQuantSpec() || 'bf16';
      reserveMiB += ['nvfp4', 'int4', 'w4a8'].includes(fmt) ? 400
        : ['fp8', 'int8', 'mxfp8'].includes(fmt) ? 650
          : 1100;
    }
    const gb = Math.floor(((freeMiB - reserveMiB) / 1024) * 10) / 10;
    return gb >= 12 ? `${gb}gb` : '';
  } catch { return ''; }
}

// An explicit vram-budget that leaves less than the vision tower's peak is the
// engine's "VisionMode::dynamic needs X MiB peak VRAM, but only Y available"
// refusal — calcVramBudget reserves that headroom, an explicit value didn't.
// Mirror the same reserve against explicit budgets when vision isn't off.
function effectiveVramBudget() {
  const explicit = String(config.vramBudget || '').trim();
  if (!explicit) return calcVramBudget();
  const vm = String(config.vision || '').trim().toLowerCase();
  if (vm === 'off') return explicit;
  const m = explicit.match(/^([\d.]+)\s*gb$/i);
  if (!m) return explicit;
  const fmt = visionQuantSpec() || 'bf16';
  const reserve = ['nvfp4', 'int4', 'w4a8'].includes(fmt) ? 0.4
    : ['fp8', 'int8', 'mxfp8'].includes(fmt) ? 0.65 : 1.1;
  const gb = Math.max(1, Math.floor((parseFloat(m[1]) - reserve) * 10) / 10);
  return `${gb}gb`;
}

// PLE table size in MiB, learned from the server log — the pin lines report it
// ("PLE io=ram (UVA pinned 10.73 GiB" / "PLE UVA pin skipped (requested N MiB").
// Re-parsed on every call so a model swap corrects itself; the cache is only a
// fallback for when the log is unreadable.
function pleSizeMiB() {
  try {
    const size = fs.statSync(LOG_FILE).size;
    const len = Math.min(size, 512 * 1024);
    const buf = Buffer.alloc(len);
    const fd = fs.openSync(LOG_FILE, 'r');
    try { fs.readSync(fd, buf, 0, len, size - len); } finally { fs.closeSync(fd); }
    const re = /PLE (?:io=ram \(UVA pinned|UVA pin skipped \(requested) ([\d.]+) (MiB|GiB)/g;
    const text = buf.toString('utf8');
    let m, miB = 0;
    while ((m = re.exec(text)) !== null) {
      miB = m[2] === 'GiB' ? Math.round(parseFloat(m[1]) * 1024) : Math.round(parseFloat(m[1]));
    }
    if (miB > 0) {
      if (Number(config.pleSizeMiB) !== miB) { config.pleSizeMiB = miB; saveConfig(); }
      return miB;
    }
  } catch { /* no log yet */ }
  return Number(config.pleSizeMiB) > 0 ? Math.round(Number(config.pleSizeMiB)) : 0;
}

// The engine's moe-host 'auto' planner reserves nothing for the PLE pin that
// follows it: with ple-io=ram the two pins compete for free RAM and the second
// cudaHostRegister OOMs, which is a fatal startup check (load.cpp:2718). So
// seppi computes the expert-tier budget itself, under TWO constraints:
//  - free RAM minus the PLE table (learned from the log) minus a churn margin;
//  - the engine pins EVERYTHING (PLE + experts + embed + drafter codebooks)
//    under a hard ~14 GiB cap; ignoring it lets the planner overfill host pins
//    until the vision/drafter codebook pin fails ("exceeds host pin"). 1.10.7
//    raised that cap instead and the planner answered by cramming expert cache
//    into VRAM until KV collapsed to 16 tokens — the cap is load-bearing.
// Explicit sizes and 'off' always win; with any other ple-io the engine
// degrades gracefully (staging/mmap) and the configured value passes through.
function effectiveMoeHostBudget() {
  const raw = String(config.moeHostBudget || '').trim();
  if (raw && raw !== 'auto') return raw;
  if (String(config.pleIo || '').trim() !== 'ram') return raw;
  const freeMiB = Math.floor(os.freemem() / 1048576);
  const pleMiB = pleSizeMiB() || 11264; // 11 GiB until the log teaches otherwise
  // 900 MiB of the 14 GiB cap stays for embed table + drafter codebooks + churn.
  const budgetMiB = Math.min(freeMiB - pleMiB - 2048, 14336 - pleMiB - 900);
  if (budgetMiB < 512) return 'off';
  return `${(Math.floor(budgetMiB / 102.4) / 10).toFixed(1)}gb`;
}

// /v1/stats behind the API key — used to report the real vision state after
// ready (the server decides at load time whether the tower fits).
async function fetchStats(timeoutMs = 2500) {
  return new Promise((resolve) => {
    let headers = {};
    try {
      const kp = expand(String(config.apiKeyPath || '').trim());
      if (kp && fs.existsSync(kp)) {
        const k = fs.readFileSync(kp, 'utf8').trim();
        if (k) headers = { Authorization: `Bearer ${k}` };
      }
    } catch { /* no key file */ }
    const req = http.get({ host: '127.0.0.1', port: config.port, path: '/v1/stats', timeout: timeoutMs, headers }, (res) => {
      let body = '';
      res.on('data', (d) => { body += d; });
      res.on('end', () => { try { resolve(JSON.parse(body)); } catch { resolve(null); } });
    });
    req.on('error', () => resolve(null));
    req.on('timeout', () => { req.destroy(); resolve(null); });
  });
}

// Best-effort POST to an /admin route with the API key; true on HTTP 2xx.
async function adminPost(routePath, body) {
  return new Promise((resolve) => {
    let payload = '{}';
    try { payload = JSON.stringify(body); } catch { /* keep {} */ }
    const headers = { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(payload) };
    try {
      const kp = expand(String(config.apiKeyPath || '').trim());
      if (kp && fs.existsSync(kp)) {
        const k = fs.readFileSync(kp, 'utf8').trim();
        if (k) headers.Authorization = `Bearer ${k}`;
      }
    } catch { /* no key file */ }
    const req = http.request({ host: '127.0.0.1', port: config.port, path: routePath, method: 'POST', timeout: 15000, headers }, (res) => {
      res.resume();
      resolve(res.statusCode >= 200 && res.statusCode < 300);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
    req.end(payload);
  });
}

// Flip one adapter on a running server (only works when the server was
// started with --lora-dir). Best effort: reports through noteBox so the open
// LoRA menu can repaint via pokeUi() without a keypress.
async function hotSwapLora(entry, enable, noteBox) {
  const { path: file, scale } = loraSplitScale(entry);
  const id = path.basename(file).replace(/\.(gguf|safetensors)$/i, '');
  if (!(await probeServer(600))) {
    noteBox.text = `${id} saved — applies on next server start`;
    pokeUi();
    return;
  }
  let p = file;
  const dir = expand(String(config.loraDir || ''));
  if (dir) {
    const rp = path.resolve(p), rd = path.resolve(dir);
    if (rp.toLowerCase().startsWith(rd.toLowerCase() + path.sep)) p = path.relative(dir, p); // jailed: relative to --lora-dir
  }
  const ok = enable
    ? await adminPost('/admin/lora/load', { adapter_id: id, path: p, strength: Number(scale) || 1 })
    : await adminPost('/admin/lora/unload', { adapter_id: id });
  noteBox.text = ok
    ? (enable ? `${id} loaded on the running server` : `${id} unloaded on the running server`)
    : `${id} saved — restart the server to apply`;
  pokeUi();
}

async function showVisionState() {
  const st = await fetchStats();
  if (!st || typeof st.has_vision !== 'boolean') return;
  if (st.has_vision) console.log(green('vision tower: on (loads on demand).'));
  else console.log(yellow('vision tower: off this run — not enough VRAM headroom (free ~1 GiB and restart to re-enable).'));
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

// ---------------------------------------------------------------------------
// Version gate: only pass flags the installed server understands
// ---------------------------------------------------------------------------

let seppiaVersionCache; // undefined = not probed yet; '' = probe failed
function seppiaVersion(exe) {
  if (seppiaVersionCache !== undefined) return seppiaVersionCache;
  seppiaVersionCache = '';
  try {
    const r = spawnSync(exe || findSeppiaExe() || 'seppia', ['--version'],
      { encoding: 'utf8', timeout: 10000, windowsHide: true });
    const m = String(r.stdout || '').match(/(\d+\.\d+(?:\.\d+)?)/);
    if (m) seppiaVersionCache = m[1];
  } catch { /* no exe / timeout */ }
  return seppiaVersionCache;
}

function versionAtLeast(v, min) {
  const a = String(v).split('.').map(Number);
  const b = String(min).split('.').map(Number);
  for (let i = 0; i < b.length; i++) {
    if ((a[i] || 0) > (b[i] || 0)) return true;
    if ((a[i] || 0) < (b[i] || 0)) return false;
  }
  return true;
}

// True when the installed server supports `min`. An unknown version returns
// false: never pass flags an old server would reject.
function serverSupports(min, exe) {
  const v = seppiaVersion(exe);
  return !!v && versionAtLeast(v, min);
}

function buildArgs(modelPath) {
  // Multi-model preset mode (seppia >= 0.8.3): the INI carries the engine
  // flags; the command line only gets server-wide ones. Falls back to the
  // single-model form when the file is missing or the server is too old.
  const preset = expand(String(config.modelsPreset || '').trim());
  const presetMode = !!(preset && fs.existsSync(preset) && serverSupports('0.8.3'));
  if (config.modelsPreset && !presetMode) {
    console.log(yellow('models preset inactive (file missing or seppia < 0.8.3) — using single-model mode'));
  }
  const args = presetMode ? ['serve', '--models-preset', preset] : ['serve', path.resolve(modelPath)];
  if (config.host) args.push('--host', config.host);
  if (presetMode) {
    const mlm = Number(config.maxLoadedModels) || 0;
    if (mlm > 1) args.push('--max-loaded-models', String(mlm));
    const qts = Number(config.queueTimeoutS) || 0;
    if (qts > 0) args.push('--queue-timeout-s', String(qts));
  } else {
    if (config.drafter && config.drafter !== 'none') {
      args.push('--drafter', config.drafter);
      if (config.drafter === 'dflash2') {
        const dp = findDrafterPath(modelPath);
        if (dp) args.push('--drafter-path', dp);
      }
    }
    const qspec = effectiveQuant();
    if (qspec) args.push('--quant', qspec);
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
    const visionPath = detectVisionWeights();
    // The engine rejects --vision-path together with --vision=off.
    if (visionPath && visionMode !== 'off') args.push(`--vision-path=${visionPath}`);
    const embedHost = config.embedHost === true ? 'on' : config.embedHost === false ? 'off' : String(config.embedHost || '');
    if (embedHost === 'on') args.push('--embed-host');
    else if (embedHost === 'off') args.push('--no-embed-host');
    const vramB = effectiveVramBudget();
    if (vramB) args.push('--vram-budget', vramB);
    if (config.kvHostBudget) args.push('--kv-host-budget', config.kvHostBudget);
    if (config.kvDisk) args.push('--kv-disk', config.kvDisk);
    if (config.kvGrow === false) args.push('--no-kv-grow');
    // v0.8.3 engine tuning — gated: older servers reject unknown flags.
    if (serverSupports('0.8.3')) {
      const spill = String(config.spillMode || '').trim();
      if (spill) args.push('--spill-mode', spill);
      const moeHost = effectiveMoeHostBudget();
      if (moeHost) args.push('--moe-host-budget', moeHost);
      const draftTokens = Number(config.draftTokens) || 0;
      if (draftTokens > 0) args.push('--draft-tokens', String(draftTokens));
      const minConf = String(config.minConfidence || '').trim();
      if (minConf) args.push(`--min-confidence=${minConf}`);
      const pleCache = String(config.pleCache || '').trim();
      if (pleCache) args.push('--ple-cache', pleCache);
    }
    const pleIo = String(config.pleIo || '').trim();
    if (pleIo) args.push('--ple-io', pleIo);
  }
  // LoRA folds into the weights at load, so it goes on the command line in
  // both modes — the engine accepts --lora alongside --models-preset.
  // --lora-dir also arms the engine's /admin/lora/load|unload routes so
  // seppi can hot-swap adapters on a running server.
  args.push(...loraArgs());
  const loraDirArg = expand(String(config.loraDir || ''));
  if (loraDirArg && serverSupports('0.8.3')) args.push('--lora-dir', loraDirArg);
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
  if (!DRY_RUN && await probeServerRetry()) {
    console.log(yellow('A server is already answering on port ' + config.port + ' — adopting it.'));
    await showVisionState();
    return true;
  }
  await waitForWarmup(); // the entry warmup owns the GPU until it exits
  const presetPath = expand(String(config.modelsPreset || '').trim());
  const presetMode = !!(presetPath && fs.existsSync(presetPath) && serverSupports('0.8.3'));
  if (presetMode) syncPresetFromConfig(presetPath);
  let modelPath = '';
  if (!presetMode) {
    const models = listModels();
    modelPath = expand(config.modelPath || '');
    if (!modelPath || !fs.existsSync(modelPath)) {
      if (models.length === 0) {
        console.error('No models found. Add folders via `seppi config` (model folders).');
        return false;
      }
      modelPath = models[0].path;
      config.modelPath = modelPath;
      saveConfig();
    }
  }
  const exe = findSeppiaExe();
  if (!exe) {
    console.error('Could not find the `seppia` executable — run `seppi update` to download and install it.');
    return false;
  }
  // A previous seppia can outlive its port (hung/crashed) while keeping its
  // host-RAM expert tier pinned — the new server then dies at open_engine.
  // Offer to clear strays before starting instead of failing mysteriously.
  const strays = seppiaPids();
  if (strays.length) {
    if (isTTY) {
      const act = await pick('A seppia process is already running', [
        { label: 'Stop it and start fresh', description: `PID ${strays.join(', ')} — not answering on port ${config.port}`, value: 'kill' },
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
  if (!presetMode && config.drafter === 'dflash2' && !findDrafterPath(modelPath)) {
    console.log(yellow('warning: dflash2 selected but no drafter weights found next to the model'));
  }
  const args = buildArgs(modelPath);

  // Surface the moe-host cap when ple-io=ram makes seppi override the engine's
  // auto planner (which reserves nothing for the PLE pin).
  const moeRaw = String(config.moeHostBudget || '').trim();
  const moeEff = effectiveMoeHostBudget();
  if (moeEff && moeEff !== moeRaw && String(config.pleIo || '').trim() === 'ram') {
    if (moeEff === 'off') console.log(yellow('warning: free RAM cannot fit the PLE pin plus an expert tier — moe-host off; close apps if the server fails to pin PLE'));
    else console.log(dim(`moe-host: expert tier capped at ${moeEff} — the engine's auto planner reserves nothing for the PLE pin`));
  }

  const keyIdx = args.indexOf('--api-key-file');
  const keyShown = keyIdx >= 0 ? path.basename(args[keyIdx + 1]) + ' @ ' + path.dirname(args[keyIdx + 1]) : 'none';
  const shownCtx = ctxSpec(activeCtx > 0 ? activeCtx : config.contextSize);
  const visW = detectVisionWeights();
  const visionShown = [config.vision || 'auto', visW ? path.basename(visW) : null].filter(Boolean).join(' + ');
  const shownModel = presetMode ? `preset:${path.basename(presetPath)}` : path.basename(modelPath);
  console.log(cyan(`Starting seppia: model=${shownModel} drafter=${presetMode ? '(preset)' : config.drafter} ctx-max=${presetMode ? '(preset)' : shownCtx} vision=${visionShown} port=${config.port} host=${config.host || '(default)'}`));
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
      // PowerShell overwrites the window title with its default ("Windows
      // PowerShell 5.1") once the host starts — set it back immediately.
      "$Host.UI.RawUI.WindowTitle = 'Seppia server'",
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
      cwd: path.dirname(path.resolve(modelPath || CONFIG_DIR)),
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
      cwd: path.dirname(path.resolve(modelPath || CONFIG_DIR)),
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
  const qspec = effectiveQuant();
  if (qspec) args.push('--quant', qspec);
  args.push('--ctx', ctxSpec(activeCtx > 0 ? activeCtx : config.contextSize));
  const prefillChunk = Number(config.prefillChunk) || 0;
  if (prefillChunk > 0) args.push('--prefill-chunk', String(prefillChunk));
  const visionMode = String(config.vision || '').trim();
  if (visionMode) args.push(`--vision=${visionMode}`);
  const visionPath = detectVisionWeights();
  // The engine rejects --vision-path together with --vision=off.
  if (visionPath && visionMode !== 'off') args.push(`--vision-path=${visionPath}`);
  const embedHost = config.embedHost === true ? 'on' : config.embedHost === false ? 'off' : String(config.embedHost || '');
  if (embedHost === 'on') args.push('--embed-host');
  else if (embedHost === 'off') args.push('--no-embed-host');
  if (config.kvHostBudget) args.push('--kv-host-budget', config.kvHostBudget);
  if (config.kvDisk) args.push('--kv-disk', config.kvDisk);
  if (config.kvGrow === false) args.push('--no-kv-grow');
  // v0.8.3 engine tuning — gated: older servers reject unknown flags.
  if (serverSupports('0.8.3')) {
    const spill = String(config.spillMode || '').trim();
    if (spill) args.push('--spill-mode', spill);
    const moeHost = effectiveMoeHostBudget();
    if (moeHost) args.push('--moe-host-budget', moeHost);
    const draftTokens = Number(config.draftTokens) || 0;
    if (draftTokens > 0) args.push('--draft-tokens', String(draftTokens));
    const minConf = String(config.minConfidence || '').trim();
    if (minConf) args.push(`--min-confidence=${minConf}`);
    const pleCache = String(config.pleCache || '').trim();
    if (pleCache) args.push('--ple-cache', pleCache);
  }
  const pleIo = String(config.pleIo || '').trim();
  if (pleIo) args.push('--ple-io', pleIo);
  args.push(...loraArgs());
  const warmLoraDir = expand(String(config.loraDir || ''));
  if (warmLoraDir && serverSupports('0.8.3')) args.push('--lora-dir', warmLoraDir);
  return args;
}

// Park the agent's warm prefix on NVMe when seppi starts, so turn 1 of any
// session restores instead of re-prefilling. Warmup needs the whole GPU, so
// it runs at entry — while the user browses menus — never next to a live
// server. startServer() and cmdBench() wait for it before spawning an engine.
let warmupJob = null; // { child, key, startedAt, ok, done } while one runs

function warmupKeyFor(modelPath, exe) {
  const engineArgs = warmupEngineArgs(modelPath);
  return crypto.createHash('sha256')
    .update(JSON.stringify({ exe, engineArgs, system: WARMUP_SYSTEM, user: WARMUP_USER }))
    .digest('hex').slice(0, 32);
}

// Model to warm: explicit config path, else the preset's load-on-startup.
// '' on fresh installs / missing models — warmup then skips silently.
function resolveWarmupModel() {
  const mp = expand(String(config.modelPath || '').trim());
  if (mp && fs.existsSync(mp)) return mp;
  const pp = expand(String(config.modelsPreset || '').trim());
  if (!pp || !fs.existsSync(pp)) return '';
  try {
    const raw = fs.readFileSync(pp, 'utf8');
    const los = (raw.match(/^\s*load-on-startup\s*=\s*(.+?)\s*$/mi) || [])[1];
    if (!los) return '';
    const parts = raw.split(/^\s*\[([^\]]+)\]\s*$/mi);
    for (let i = 1; i < parts.length; i += 2) {
      if (parts[i].trim() !== los) continue;
      const m = (parts[i + 1].match(/^\s*model\s*=\s*(.+?)\s*$/mi) || [])[1];
      if (m) { const p = expand(m); if (fs.existsSync(p)) return p; }
    }
  } catch { /* unreadable ini */ }
  return '';
}

// Fire-and-forget entry warmup (auto mode: quiet skips).
async function startEntryWarmup() { await startWarmup(false); }

// Shared spawn path for entry warmup and the manual menu. Returns '' on
// success or quiet auto-skip; for manual calls, a human-readable reason when
// it can't/won't run. Auto mode also stays quiet when a recent attempt is
// in flight (its child may outlive the previous seppi).
async function startWarmup(manual = false) {
  try {
    if (!manual && (DRY_RUN || config.warmup === false)) return '';
    if (await probeServer(800)) return manual ? 'a server is running — warmup needs the GPU exclusively' : '';
    if (warmupJob) return manual ? 'a warmup is already running' : '';
    const exe = findSeppiaExe();
    if (!exe) return manual ? 'seppia engine not installed (run `seppi update`)' : '';
    if (String(config.kvDisk || '').trim() === 'off') return manual ? 'kv-disk is off — nowhere to park (enable KV disk parking first)' : '';
    const modelPath = resolveWarmupModel();
    if (!modelPath) return manual ? 'no model found — configure one first' : '';
    const key = warmupKeyFor(modelPath, exe);
    if (config.warmupKey === key) return manual ? 'this prefix is already parked' : '';
    if (!manual && config.warmupPending === key && Date.now() - Number(config.warmupPendingAt || 0) < 30 * 60 * 1000) return '';
    const payloadFile = path.join(CONFIG_DIR, 'warmup.json');
    fs.mkdirSync(CONFIG_DIR, { recursive: true });
    fs.writeFileSync(payloadFile, JSON.stringify({
      messages: [
        { role: 'system', content: WARMUP_SYSTEM },
        { role: 'user', content: WARMUP_USER },
      ],
      tools: [],
    }));
    const child = spawn(exe, ['warmup', ...warmupEngineArgs(modelPath), '--messages', payloadFile],
      { stdio: 'ignore', windowsHide: true });
    const job = { child, key, startedAt: Date.now(), ok: null };
    job.done = new Promise((resolve) => {
      const finish = (ok) => {
        job.ok = ok;
        if (ok) config.warmupKey = key;
        if (config.warmupPending === key) { config.warmupPending = ''; config.warmupPendingAt = 0; }
        try { saveConfig(); } catch { /* config unwritable */ }
        resolve();
      };
      child.on('error', () => finish(false));
      child.on('exit', (c) => finish(c === 0));
    });
    warmupJob = job;
    config.warmupPending = key;
    config.warmupPendingAt = Date.now();
    saveConfig();
    console.log(cyan('⏳ Warming up KV prefix in the background (one-time per config change)…'));
    return '';
  } catch (e) {
    return manual ? `warmup failed: ${e && e.message ? e.message : e}` : '';
  }
}

function cancelWarmup() {
  const job = warmupJob;
  if (!job) return;
  try { job.child.kill(); } catch { /* already gone */ }
  if (config.warmupPending === job.key) { config.warmupPending = ''; config.warmupPendingAt = 0; }
  warmupJob = null;
  try { saveConfig(); } catch { /* config unwritable */ }
  console.log(yellow('warmup cancelled'));
}

async function warmupMenu() {
  for (;;) {
    const running = !!warmupJob;
    const act = await pick('KV warmup', [
      running
        ? { label: 'Cancel running warmup', description: 'proceed without the parked prefix', value: 'cancel' }
        : { label: 'Start warmup now', description: config.warmupKey ? 'a prefix is already parked for the current config' : 'park the agent prefix on NVMe', value: 'start' },
      { label: 'Restart warmup', description: 'cancel and re-park from scratch', value: 'restart' },
      { label: 'Back', value: 'back' },
    ], { current: null });
    if (!act || act === 'back') return;
    if (act === 'cancel') { cancelWarmup(); continue; }
    if (act === 'restart') cancelWarmup();
    const why = await startWarmup(true);
    if (why) console.log(yellow(why));
  }
}

// Serialize the GPU: block until an in-flight warmup exits. Esc/c/x cancels
// (the child is killed and startup proceeds without the parked prefix). The
// bar is an asymptotic time estimate — the engine's progress isn't observable
// through stdio:'ignore' — capped at 99% until the real exit arrives.
async function waitForWarmup(what = 'server start') {
  const job = warmupJob;
  if (!job) return;
  const BAR = 26;
  const killT = setTimeout(() => { try { job.child.kill(); } catch { /* already gone */ } }, 180000);
  if (isTTY) {
    const line = () => {
      const el = (Date.now() - job.startedAt) / 1000;
      const pct = Math.min(99, Math.round(100 * (1 - Math.exp(-el / 40))));
      const filled = Math.round((pct / 100) * BAR);
      process.stdout.write('\r\x1b[K⏳ warmup ' + '█'.repeat(filled) + '░'.repeat(BAR - filled)
        + ' ' + String(pct).padStart(3) + '%  (' + Math.round(el) + 's — ' + what + ' deferred, Esc cancels)');
    };
    line();
    const iv = setInterval(line, 250);
    let onKey = null;
    const cancelP = new Promise((res) => {
      ensureKeypress();
      process.stdin.setRawMode(true);
      process.stdin.resume();
      onKey = (_s, key) => {
        if (key && (key.name === 'escape' || key.name === 'c' || key.name === 'x')) res(true);
      };
      process.stdin.on('keypress', onKey);
    });
    const cancelled = await Promise.race([cancelP, job.done.then(() => false)]);
    clearInterval(iv);
    if (onKey) {
      process.stdin.removeListener('keypress', onKey);
      process.stdin.setRawMode(false);
      process.stdin.pause();
    }
    process.stdout.write('\r\x1b[K');
    if (cancelled) {
      clearTimeout(killT);
      try { job.child.kill(); } catch { /* already gone */ }
      if (config.warmupPending === job.key) { config.warmupPending = ''; config.warmupPendingAt = 0; }
      warmupJob = null;
      try { saveConfig(); } catch { /* config unwritable */ }
      console.log(yellow('warmup cancelled — ' + what + ' proceeding without the parked prefix'));
      return;
    }
  } else {
    console.log('warmup in progress — ' + what + ' deferred until it finishes');
    await job.done;
  }
  clearTimeout(killT);
  warmupJob = null;
  if (job.ok) console.log(green('✓ warm prefix parked'));
  else console.log(yellow('Warmup failed (non-fatal) — first response will re-prefill.'));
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
  const hintsSeen = new Set(); // one-shot banner diagnostics
  // A failure pattern in the log does NOT mean the server is down: the engine
  // recovers from some of these on its own (e.g. retries a vision mode) and
  // still comes up healthy. Record the first match and only act on it if the
  // process actually dies or the deadline passes — a server that becomes ready
  // wins over any logged warning.
  let pending = null; // { kind: 'kv'|'vision'|'hostpin'|'gpu', m }
  while (Date.now() < deadline) {
    if (await probeServer(1000)) {
      console.log(green(`Server is ready (${Math.round((Date.now() - t0) / 1000)}s).`));
      await showVisionState();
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
    // v0.8.3 renders CLI conflict groups and spec-disable reasons in the
    // startup banner — surface them once instead of letting the server run
    // with a silently degraded configuration.
    for (const line of tail.split('\n')) {
      const t = line.trim();
      if (!t) continue;
      if (!hintsSeen.has('conflict') && /mutually exclusive|conflicting (options|flags)|option conflict/i.test(t)) {
        hintsSeen.add('conflict');
        console.log(yellow(`startup conflict: ${t.slice(0, 160)}`));
        console.log(yellow('  check the assembled flags (seppi --dry-run): preset and single-model args cannot mix.'));
      }
      if (!hintsSeen.has('spec') && /(?:spec|drafter|mtp)\b[^\n]{0,80}(?:disabled|unavailable|not supported)|disable[^\n]{0,40}(?:spec|drafter)/i.test(t)) {
        hintsSeen.add('spec');
        console.log(dim(`note: ${t.slice(0, 160)}`));
      }
    }
    // Record failure patterns (first match wins) without acting on them yet —
    // the server may still recover and answer /health on its own.
    if (!pending) {
      const m = tail.match(/requested context \((\d+) tokens?, ([\d.]+) MiB KV\) exceeds .*?\(([\d.]+) MiB\)/);
      const vm = m ? null : tail.match(/VisionMode::(\w+) needs ([\d.]+) MiB peak VRAM, but only ([\d.]+) MiB is available/i);
      if (m) pending = { kind: 'kv', m };
      else if (vm) pending = { kind: 'vision', m: vm };
      else if (HOST_PIN_RE.test(tail)) pending = { kind: 'hostpin' };
      else if (GPU_CRASH_RE.test(tail)) pending = { kind: 'gpu' };
    }
    if (pending && seppiaPids().length === 0) {
      // The process is gone — it can't recover; offer the recovery now.
      return (await handlePendingError(pending)) ? 'retry' : 'dismissed';
    }
    if (Date.now() - beat > 15000) {
      beat = Date.now();
      console.log(dim(`  … starting (${Math.round((Date.now() - t0) / 1000)}s)${lastInfo ? ' · ' + lastInfo.slice(-110) : ''}`));
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
  // Deadline passed: if a failure pattern was logged and the server never
  // answered, the recovery menu is the useful next step.
  if (pending) return (await handlePendingError(pending)) ? 'retry' : 'dismissed';
  return 'timeout';
}

// Run the recovery handler for a logged failure pattern.
async function handlePendingError(p) {
  if (p.kind === 'kv') return handleVramShortfall(p.m);
  if (p.kind === 'vision') return handleVisionVram(p.m);
  if (p.kind === 'hostpin') return handleHostPin();
  if (p.kind === 'gpu') return handleGpuCrash();
  return false;
}

// Seppia refused to start: KV for --ctx does not fit VRAM. With the auto:CAP
// emission this error should no longer occur (the server fits the context to
// free VRAM itself) — this is the safety net for a fixed ctx (SEPPIA_CTX env,
// older server). Offer the largest context that fits (10% headroom, 4K
// granularity) and restart if asked. Returns true when a restart was initiated.
// After two failed restarts the menu stops appearing: re-offering the same
// retry loop is noise, not help.
let vramShortfallRetries = 0;
async function handleVramShortfall(m) {
  if (vramShortfallRetries >= 2) {
    console.log(yellow('Context still does not fit after retries — lower the context cap in settings or free GPU memory.'));
    return;
  }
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
  vramShortfallRetries++;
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
let visionAutoTried = false;

async function handleVisionVram(m) {
  // First shortfall: silently retry once with vision=auto (this run only —
  // saved config untouched). Background GPU apps (browsers, shells, RGB
  // software) can eat the ~1 GiB dynamic mode reserves; making the user pick
  // from a menu every launch is the annoyance this removes.
  if (!visionAutoTried) {
    visionAutoTried = true;
    console.log(yellow(`Vision mode "${m[1]}" needs ${m[2]} MiB of VRAM headroom; only ${m[3]} MiB was free — retrying once with vision auto (server picks what fits; your saved setting is unchanged).`));
    const prevVision = config.vision;
    config.vision = 'auto';
    await stopServer();
    await new Promise((r) => setTimeout(r, 2500));
    await startServer();
    config.vision = prevVision;
    return true;
  }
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

// The Model tab: choose a model, or manage the multi-model preset.
async function pickModelEntry() {
  const v = await pick('Model', [
    {
      label: 'Choose model…',
      description: config.modelPath ? path.basename(path.dirname(expand(config.modelPath))) : '(not set)',
      value: 'choose',
    },
    {
      label: 'Model preset (multi-model)…',
      description: config.modelsPreset ? config.modelsPreset : 'off — single-model mode',
      value: 'preset',
    },
  ], { current: 'choose' });
  if (v === 'choose') await pickModel();
  else if (v === 'preset') await pickPreset();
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
// Since seppia 0.8.3 the ternary/k8v4/int4/fp4 formats are Inkling-2-Mini
// only — other families accept bf16/fp8/int8/seal2..seal42 and reject the
// rest at startup, so the picker marks them.
const INKLING_ONLY_KV = new Set(['k8v4', 'tq3', 'tq4', 'int4', 'fp4']);
const KV_PRESETS = [
  ['seal2', '2-bit SealKV — smallest KV cache'],
  ['seal3', '3-bit SealKV'],
  ['seal4', '4-bit SealKV'],
  ['seal42', '4.2-bit SealKV'],
  ['tq3', '3-bit ternary (Inkling-2 only)'],
  ['tq4', '4-bit ternary (Inkling-2 only)'],
  ['k8v4', 'int8 keys / 4-bit values (Inkling-2 only)'],
  ['fp8', '8-bit float — near-lossless'],
  ['int8', '8-bit integer'],
  ['int4', '4-bit integer (Inkling-2 only)'],
  ['fp4', '4-bit float (Inkling-2 only)'],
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
  warnInklingOnlyKv();
}

// seppia >= 0.8.3 rejects Inkling-2-only KV formats for every other family.
// Best-effort name check: warn, don't block (the startup watcher catches the
// server's own rejection too).
function warnInklingOnlyKv() {
  const m = String(config.quant || '').match(/(?:^|,)kv=([a-z0-9_]+)/i);
  const kv = m && m[1].toLowerCase();
  if (kv && INKLING_ONLY_KV.has(kv) && !/inkling/i.test(String(config.modelPath || ''))) {
    console.log(yellow(`warning: kv=${kv} is Inkling-2-only — seppia >= 0.8.3 rejects it for other model families`));
  }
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
  const v = await pick('API type',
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
  // Tower quant lives here (vision section), not in the global quant spec.
  const vq = await pick('Vision tower quant', [
    { label: 'auto (engine default)', description: "don't pin a tower format", value: '' },
    { label: 'fp8', description: 'halves tower VRAM vs bf16 (~500 MiB peak)', value: 'fp8' },
    { label: 'int8', description: 'same size as fp8, different precision', value: 'int8' },
    { label: 'mxfp8', description: 'microscaling fp8', value: 'mxfp8' },
    { label: 'nvfp4', description: 'smallest tower (~250 MiB), quality cost', value: 'nvfp4' },
    { label: 'int4', description: '4-bit tower weights', value: 'int4' },
    { label: 'w4a8', description: '4-bit weights / 8-bit activations', value: 'w4a8' },
    { label: 'bf16', description: 'full-precision tower (~1 GiB peak)', value: 'bf16' },
  ], { current: String(config.visionQuant || '') });
  if (vq === undefined) { saveConfig(); return; }
  config.visionQuant = vq;
  saveConfig();
  // Weights are a separate setting: picking a mode above must never wipe them.
  for (;;) {
    const cur = String(config.visionPath || '');
    const cands = listVisionCandidates();
    const dirs = Array.isArray(config.visionDirs) ? config.visionDirs : [];
    const items = [
      { label: cur ? path.basename(cur) : '(auto)', description: cur || (cands.length ? `first found: ${path.basename(cands[0])}` : 'nothing found — add a vision folder'), value: 'keep' },
    ];
    for (const p of cands.slice(0, 12)) items.push({ label: path.basename(p), description: p, value: p });
    items.push(
      { label: 'Vision dirs…', description: dirs.length ? dirs.length + ' folder(s) scanned' : 'no folders yet — dropdown stays empty', value: '__dirs__' },
      { label: 'Set path manually…', description: 'exact mmproj file (gguf/safetensors)', value: 'set' },
      { label: 'Clear', description: "don't pass --vision-path", value: 'clear' },
    );
    const act = await pick('Vision weights (mmproj)', items, { current: cands.includes(cur) ? cur : null });
    if (act === undefined) return;
    if (act === '__dirs__') { await manageVisionDirs(); continue; }
    if (act === 'set') {
      const t = await promptText('mmproj path (empty = omit --vision-path):', cur,
        (x) => (!x || fs.existsSync(expand(x))) ? null : 'path not found');
      if (t === undefined) return;
      config.visionPath = t ? expand(t) : '';
    } else if (act === 'clear') {
      config.visionPath = '';
    } else if (act !== 'keep') {
      config.visionPath = act; // picked a candidate file from the dropdown
    }
    break;
  }
  saveConfig();
}

// Add/remove the folders the mmproj dropdown scans. Only listed folders ever
// contribute candidates — no implicit model-folder scans.
async function manageVisionDirs() {
  for (;;) {
    const dirs = Array.isArray(config.visionDirs) ? config.visionDirs : [];
    const items = dirs.map((d, i) => ({ label: d, description: 'remove this folder', value: String(i) }));
    items.push({ label: 'Add folder…', description: 'scanned for mmproj weights (one level of subdirs)', value: '__add__' });
    items.push({ label: 'Done', value: '__done__' });
    const act = await pick('Vision folders', items, { current: null });
    if (!act || act === '__done__') return;
    if (act === '__add__') {
      const t = await promptText('Folder to scan (empty = cancel):', '',
        (x) => (!x || fs.existsSync(expand(x))) ? null : 'directory not found');
      if (t === undefined) continue;
      if (t) {
        if (!Array.isArray(config.visionDirs)) config.visionDirs = [];
        const p = expand(t);
        if (!config.visionDirs.includes(p)) config.visionDirs.push(p);
        saveConfig();
      }
      continue;
    }
    config.visionDirs.splice(Number(act), 1);
    saveConfig();
  }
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

async function pickMoeHost() {
  const cur = String(config.moeHostBudget || '').trim();
  const v = await pick('MoE host budget', [
    { label: '(omit — server default)', description: 'planner decides how many expert layers stay in host RAM', value: '' },
    { label: 'auto', description: 'explicit auto budget (capped seppi-side when ple-io=ram so the PLE pin fits)', value: 'auto' },
    { label: 'off', description: 'no host backing — every expert layer must fit in VRAM', value: 'off' },
    { label: 'custom size…', description: 'cap pinned host RAM for experts, e.g. 8gb', value: '__custom__' },
  ], { current: config.moeHostBudget || '' });
  if (v === undefined) return;
  if (v !== '__custom__') {
    config.moeHostBudget = v;
    saveConfig();
    return;
  }
  const t = await promptText('MoE host budget (size+unit, e.g. 8gb):', cur && cur !== 'auto' ? cur : '',
    (x) => (!x || /^\d+(\.\d+)?\s?(b|k|kb|m|mb|g|gb)$/i.test(x.trim())) ? null : 'use a size with unit, e.g. 8gb');
  if (t !== undefined) { config.moeHostBudget = t.trim(); saveConfig(); }
}

async function pickKvDisk() {
  const current = String(config.kvDisk || '');
  const items = [
    { label: 'off', description: 'kv-disk = off — parked KV dies with the server; warmup park step fails', value: 'off' },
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

// LoRA manager: one list of every adapter seppi knows — the ones already
// enabled plus everything found in the scan folder. Enter toggles and saves
// IMMEDIATELY (no Done step), so adapters are live in the config the moment
// you flip them. config.loraAdapters is the single source of truth for server
// args; config.loraDir is only remembered as "where to look", so reopening
// this menu never asks for the folder path again.
async function pickLora() {
  let cursorAt = null;
  const noteBox = { text: '' };
  for (;;) {
    const dir = expand(String(config.loraDir || ''));
    const found = dir && fs.existsSync(dir) ? listLoraAdapters(dir) : [];
    const chosen = (config.loraAdapters || []).map((s) => String(s).trim()).filter(Boolean);
    const known = [...chosen];
    for (const f of found) if (!known.some((e) => loraDedupeKey(e) === loraDedupeKey(f))) known.push(f);
    const items = known.map((p) => {
      const { path: file, scale } = loraSplitScale(p);
      const on = chosen.some((e) => loraDedupeKey(e) === loraDedupeKey(p));
      return {
        label: `${on ? '[x] ' : '[ ] '}${path.basename(file)}`,
        description: `${path.dirname(file)}${scale ? `  ·  scale ${scale}` : ''}`,
        value: p,
        color: on ? 'green' : undefined,
      };
    });
    items.push({ label: 'Scan a different folder…', description: dir || 'no folder set yet', value: '__folder__' });
    items.push({ label: 'Type adapter paths…', description: 'comma-separated, optional :scale', value: '__paths__' });
    items.push({ label: 'Back', description: chosen.length ? `${chosen.length} enabled — saved` : 'nothing enabled', value: '__back__' });
    const sel = await pick(`LoRA adapters — ${chosen.length} enabled · Enter toggles instantly`, items, { current: cursorAt, get footer() { return noteBox.text; } });
    cursorAt = null;
    if (sel === undefined || sel === '__back__') return;
    if (sel === '__folder__') {
      const d = await promptText('LoRA folder:', dir, (x) => (fs.existsSync(x) ? null : 'folder not found'));
      if (d !== undefined) { config.loraDir = d; saveConfig(); }
      continue;
    }
    if (sel === '__paths__') {
      const t = await promptText('LoRA paths, comma-separated (optional :scale):', chosen.join(', '));
      if (t !== undefined) {
        config.loraAdapters = t.split(',').map((s) => s.trim()).filter(Boolean);
        saveConfig();
      }
      continue;
    }
    // adapter item: flip it and save right away, then hot-swap it on a
    // running server (best effort — needs the server started with --lora-dir)
    const nowOn = !chosen.some((e) => loraDedupeKey(e) === loraDedupeKey(sel));
    const next = nowOn
      ? [...chosen, sel]
      : chosen.filter((e) => loraDedupeKey(e) !== loraDedupeKey(sel));
    config.loraAdapters = next;
    saveConfig();
    cursorAt = sel;
    noteBox.text = '';
    void hotSwapLora(sel, nowOn, noteBox);
  }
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

// ---------------------------------------------------------------------------
// Multi-model presets (seppia >= 0.8.3, --models-preset)
// ---------------------------------------------------------------------------

function slugId(name) {
  return String(name).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'model';
}

// Generates ~/.seppi/models.ini from the detected models: the user toggles
// which folders join the preset, picks one to load on startup, and the shared
// [*] section inherits the current engine preferences (ctx/drafter/quant/...).
async function generateModelsPreset() {
  const models = listModels();
  if (!models.length) {
    console.log('No models found. Add folders via `seppi config` → Model search folders.');
    return;
  }
  const chosen = [];
  for (;;) {
    const items = models.map((m) => ({
      label: `${chosen.some((c) => c.path === m.path) ? '[x] ' : '[ ] '}${m.label}`,
      description: m.root,
      value: m.path,
    }));
    items.push({ label: 'Done', description: chosen.length ? `${chosen.length} selected` : 'select at least one', value: '__done__' });
    const sel = await pick('Models in the preset (toggle, then Done)', items, { clearScreen: true });
    if (sel === undefined || sel === '__done__') break;
    const i = chosen.findIndex((c) => c.path === sel);
    if (i >= 0) chosen.splice(i, 1);
    else {
      const m = models.find((x) => x.path === sel);
      if (m) chosen.push(m);
    }
  }
  if (!chosen.length) { console.log('Preset not changed (no models selected).'); return; }

  // Stable section ids (the /v1/models names), de-duplicated.
  const ids = new Map();
  const used = new Set();
  for (const m of chosen) {
    const base = slugId(m.label);
    let id = base;
    for (let n = 2; used.has(id); n++) id = `${base}-${n}`;
    used.add(id);
    ids.set(m.path, id);
  }

  const losItems = chosen.map((m) => ({ label: m.label, description: ids.get(m.path), value: ids.get(m.path) }));
  losItems.push({ label: '(lazy — load on first request)', description: 'no load-on-startup', value: '' });
  const los = await pick('Load on startup', losItems);
  if (los === undefined) return;

  const p = path.join(CONFIG_DIR, 'models.ini');
  const lines = ['version = 1', '', '[*]'];
  if (los) lines.push(`load-on-startup = ${los}`);
  lines.push(`ctx = ${ctxSpec(activeCtx > 0 ? activeCtx : config.contextSize)}`);
  if (config.drafter && config.drafter !== 'none') lines.push(`drafter = ${config.drafter}`);
  const qspec = effectiveQuant();
  if (qspec) lines.push(`quant = ${qspec}`);
  const ehPreset = config.embedHost === true ? 'on' : config.embedHost === false ? 'off' : String(config.embedHost || '');
  if (ehPreset === 'on') lines.push('embed-host = on');
  else if (ehPreset === 'off') lines.push('embed-host = off');
  if (String(config.pleIo || '').trim()) lines.push(`ple-io = ${String(config.pleIo).trim()}`);
  if (String(config.pleCache || '').trim()) lines.push(`ple-cache = ${String(config.pleCache).trim()}`);
  const moeP = effectiveMoeHostBudget();
  if (moeP) lines.push(`moe-host-budget = ${moeP}`);
  // Engine keys the preset loader honours but the old writer dropped — without
  // kv-disk the KV auto-fit eats all VRAM and the vision tower can't load.
  const kvDiskP = String(config.kvDisk || '').trim();
  if (kvDiskP) lines.push(`kv-disk = ${kvDiskP}`);
  const vramBP = effectiveVramBudget();
  if (vramBP) lines.push(`vram-budget = ${vramBP}`);
  const kvHostP = String(config.kvHostBudget || '').trim();
  if (kvHostP) lines.push(`kv-host-budget = ${kvHostP}`);
  const spillP = String(config.spillMode || '').trim();
  if (spillP) lines.push(`spill-mode = ${spillP}`);
  const draftP = Number(config.draftTokens) || 0;
  if (draftP > 0) lines.push(`draft-tokens = ${draftP}`);
  const minConfP = String(config.minConfidence || '').trim();
  if (minConfP) lines.push(`min-confidence = ${minConfP}`);
  const chunkP = Number(config.prefillChunk) || 0;
  if (chunkP > 0) lines.push(`prefill-chunk = ${chunkP}`);
  const visionMode = String(config.vision || '').trim();
  if (visionMode) lines.push(`vision = ${visionMode}`);
  const visionPath = detectVisionWeights();
  if (visionPath && visionMode !== 'off') lines.push(`vision-path = ${visionPath}`);
  lines.push('');
  for (const m of chosen) {
    lines.push(`[${ids.get(m.path)}]`);
    lines.push(`model = ${m.path}`);
    // No `alias =` line on purpose: seppia treats alias as the model ID
    // (it replaces the section name), which would desync load-on-startup.
    // dflash2 weights are model-relative: single-model mode discovers them
    // via findDrafterPath(), so the INI must carry the path explicitly.
    if (config.drafter === 'dflash2') {
      const dp = findDrafterPath(m.path);
      if (dp) lines.push(`drafter-path = ${dp}`);
      else console.log(yellow(`warning: dflash2 selected but no drafter weights found for ${m.label}`));
    }
    lines.push('');
  }
  fs.writeFileSync(p, lines.join('\r\n'));
  config.modelsPreset = p;
  saveConfig();
  console.log(green(`Wrote ${p} (${chosen.length} model${chosen.length === 1 ? '' : 's'}) — seppi now launches with --models-preset.`));
  console.log(dim(`Per-model tuning: edit the INI, or restart the server after changes. Max loaded: config → Advanced → Max loaded models.`));
}

// Rewrites the preset's [*] section from the current config, preserving model
// sections and load-on-startup. Without this, config edits (vision fallbacks,
// PLE/MoE menu changes) never reach a preset-launched server — the stale INI
// silently wins and retries become no-ops.
function syncPresetFromConfig(iniPath) {
  let raw = '';
  try { raw = fs.readFileSync(iniPath, 'utf8'); } catch { return; }
  const sections = [];
  let cur = null;
  for (const line of raw.split(/\r?\n/)) {
    const m = line.match(/^\s*\[([^\]]+)\]\s*$/);
    if (m) { cur = { name: m[1], lines: [] }; sections.push(cur); }
    else if (cur) cur.lines.push(line);
  }
  const star = sections.find((s) => s.name === '*');
  if (!star) return;
  // Adopt a hand-edited ple-io so the rewrite below preserves it (and so the
  // moe-host cap can see ram pinning).
  if (!String(config.pleIo || '').trim()) {
    const pleLine = star.lines.find((l) => /^\s*ple-io\s*=/.test(l));
    const pleV = pleLine ? pleLine.split('=')[1].trim() : '';
    if (pleV) { config.pleIo = pleV; saveConfig(); }
  }
  const losLine = star.lines.find((l) => /^\s*load-on-startup\s*=/.test(l)) || '';
  const los = losLine.split('=')[1] ? losLine.split('=')[1].trim() : '';
  const lines = [];
  if (los) lines.push(`load-on-startup = ${los}`);
  lines.push(`ctx = ${ctxSpec(activeCtx > 0 ? activeCtx : config.contextSize)}`);
  if (config.drafter && config.drafter !== 'none') lines.push(`drafter = ${config.drafter}`);
  const qspec = effectiveQuant();
  if (qspec) lines.push(`quant = ${qspec}`);
  const eh = config.embedHost === true ? 'on' : config.embedHost === false ? 'off' : String(config.embedHost || '');
  if (eh === 'on') lines.push('embed-host = on');
  else if (eh === 'off') lines.push('embed-host = off');
  if (String(config.pleIo || '').trim()) lines.push(`ple-io = ${String(config.pleIo).trim()}`);
  if (String(config.pleCache || '').trim()) lines.push(`ple-cache = ${String(config.pleCache).trim()}`);
  const moeP = effectiveMoeHostBudget();
  if (moeP) lines.push(`moe-host-budget = ${moeP}`);
  const kvd = String(config.kvDisk || '').trim();
  if (kvd) lines.push(`kv-disk = ${kvd}`);
  const vrb = effectiveVramBudget();
  if (vrb) lines.push(`vram-budget = ${vrb}`);
  const khb = String(config.kvHostBudget || '').trim();
  if (khb) lines.push(`kv-host-budget = ${khb}`);
  const sp = String(config.spillMode || '').trim();
  if (sp) lines.push(`spill-mode = ${sp}`);
  const dt = Number(config.draftTokens) || 0;
  if (dt > 0) lines.push(`draft-tokens = ${dt}`);
  const mc = String(config.minConfidence || '').trim();
  if (mc) lines.push(`min-confidence = ${mc}`);
  const pc = Number(config.prefillChunk) || 0;
  if (pc > 0) lines.push(`prefill-chunk = ${pc}`);
  const vm = String(config.vision || '').trim();
  if (vm) lines.push(`vision = ${vm}`);
  const vp = expand(String(config.visionPath || '').trim());
  if (vp && vm !== 'off') lines.push(`vision-path = ${vp}`);
  star.lines = lines;
  const out = ['version = 1', ''];
  for (const s of sections) {
    out.push(`[${s.name}]`);
    out.push(...s.lines);
    out.push('');
  }
  fs.writeFileSync(iniPath, out.join('\r\n'));
}

async function pickPreset() {
  const cur = String(config.modelsPreset || '');
  const exists = cur && fs.existsSync(expand(cur));
  const action = await pick('Model preset (multi-model)', [
    {
      label: exists ? 'Regenerate models.ini…' : 'Generate models.ini…',
      description: 'pick models + load-on-startup from detected folders',
      value: 'gen',
    },
    { label: 'Use an existing file…', description: 'a models.ini you manage elsewhere', value: 'existing' },
    {
      label: 'Turn off (single-model mode)',
      description: exists || cur ? `currently: ${cur}` : 'already off',
      value: 'off',
    },
  ]);
  if (action === 'gen') return generateModelsPreset();
  if (action === 'existing') {
    const t = await promptText('models.ini path (empty = off):', cur,
      (x) => (!x || fs.existsSync(expand(x))) ? null : 'file not found');
    if (t !== undefined) { config.modelsPreset = t ? expand(t) : ''; saveConfig(); }
    return;
  }
  if (action === 'off') { config.modelsPreset = ''; saveConfig(); }
}

async function pickEmbedHost() {
  const cur = config.embedHost === true ? 'on' : config.embedHost === false ? 'off' : String(config.embedHost || 'auto');
  const v = await pick('Embed host RAM', [
    { label: 'auto', description: 'memory planner decides (server default)', value: 'auto' },
    { label: 'on', description: '--embed-host: BF16 table in pinned host RAM — frees VRAM', value: 'on' },
    { label: 'off', description: '--no-embed-host: keep the table in VRAM', value: 'off' },
  ], { current: cur });
  if (v !== undefined) { config.embedHost = v; saveConfig(); }
}

async function pickPleIo() {
  const v = await pick('PLE table IO', [
    { label: 'auto (server)', description: 'pinned RAM → mmap → direct, as resources allow', value: '' },
    { label: 'ram', description: 'pin the table in host RAM — fastest; needs pin budget', value: 'ram' },
    { label: 'mmap', description: 'OS page cache', value: 'mmap' },
    { label: 'direct', description: 'batched O_DIRECT NVMe streaming (low-RAM path)', value: 'direct' },
  ], { current: String(config.pleIo || '') });
  if (v !== undefined) { config.pleIo = v; saveConfig(); }
}

async function pickPleCache() {
  const cur = String(config.pleCache || '').trim();
  const v = await pick('PLE cache (--ple-cache)', [
    { label: 'auto (server)', description: 'bounded host-RAM cache, omit the flag', value: '' },
    { label: 'off', description: 'disable the cache', value: 'off' },
    { label: 'custom size…', description: 'MiB integer or size+unit (e.g. 512mb, 2gb)', value: '__custom__' },
  ], { current: cur === 'off' ? 'off' : cur && cur !== 'auto' ? '__custom__' : '' });
  if (v === undefined) return;
  if (v !== '__custom__') { config.pleCache = v; saveConfig(); return; }
  const t = await promptText('PLE cache (auto, off, or a size; empty = omit):', cur,
    (x) => (!x.trim() || /^(auto|off|none|\d+(\.\d+)?(kib|mib|gib|kb|mb|gb|k|m|g|b)?)$/i.test(x.trim())) ? null : 'auto, off, or a size like 512mb');
  if (t !== undefined) { config.pleCache = t.trim(); saveConfig(); }
}

async function pickSpillMode() {
  const v = await pick('Spill mode (seppia >= 0.8.3)', [
    { label: 'auto (server default)', description: 'hybrid when the CPU can compute misses, else gpu', value: '' },
    { label: 'hybrid', description: 'CPU miss-compute + GPU LRU for spilled MoE experts', value: 'hybrid' },
    { label: 'gpu', description: 'GPU-only LRU cache for spilled experts', value: 'gpu' },
  ], { current: String(config.spillMode || '') });
  if (v !== undefined) { config.spillMode = v; saveConfig(); }
}

async function pickDraftTuning() {
  const t = await promptText('Draft tokens per round (0 = server default):', String(Number(config.draftTokens) || 0),
    (x) => /^\d+$/.test(x) ? null : 'enter a non-negative integer');
  if (t !== undefined) { config.draftTokens = Number(t); saveConfig(); }
  const c = await promptText('Min draft confidence 0..1 (empty = server default):', String(config.minConfidence || ''),
    (x) => (!x || (Number(x) >= 0 && Number(x) <= 1)) ? null : 'enter 0..1 or empty');
  if (c !== undefined) { config.minConfidence = c.trim(); saveConfig(); }
}

async function pickAdvanced() {
  for (;;) {
    const action = await pick('Advanced', [
    { label: 'Elastic KV grow', description: config.kvGrow === false ? 'off (--no-kv-grow)' : 'on (server default)', value: 'kvgrow' },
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
    { label: 'VRAM budget', description: config.vramBudget || '(unset)', value: 'vram' },
    { label: 'KV host parking', description: config.kvHostBudget || 'off (fast)', value: 'kvh' },
    { label: 'KV disk parking', description: config.kvDisk || 'off', value: 'kvd' },
    { label: 'MoE host budget', description: config.moeHostBudget || 'auto (server)', value: 'mohb' },
    { label: 'Prefill chunk', description: (Number(config.prefillChunk) > 0) ? `${config.prefillChunk} tokens` : 'server default', value: 'prefill' },
    { label: 'Warmup prefix', description: config.warmup === false ? 'off — no prefix pre-parking' : 'on — parks the agent prefix when seppi starts', value: 'warmup' },
    { label: 'Max loaded models', description: String(Number(config.maxLoadedModels) || 1), value: 'mlm' },
    { label: 'Queue timeout (s)', description: `cold-swap headroom: ${Number(config.queueTimeoutS) || 0}`, value: 'qts' },
    { label: 'Draft tuning', description: `${Number(config.draftTokens) || 'auto'} tokens · confidence ${config.minConfidence || 'auto'}`, value: 'draft' },
    { label: 'Extra args', description: config.extraArgs || '(none)', value: 'extra' },
    { label: 'Model search folders', description: (config.modelFolders || []).join(', ') || defaultModelRoots().join(', '), value: 'folders' },
    { label: 'Back', value: '__back__' },
  ], { current: null });
    if (action === '__back__') return;
    if (!action) return; // Ctrl-C on Advanced → main settings menu (submenu cancels stay here)
    if (action === 'reserve') {
      await pickReserve();
    } else if (action === 'guard') {
      await pickGuard();
    } else if (action === 'vram') {
    await pickVram();
  } else if (action === 'kvh') {
    await pickKvHost();
  } else if (action === 'kvd') {
    await pickKvDisk();
  } else if (action === 'mohb') {
    await pickMoeHost();
  } else if (action === 'prefill') {
    await pickPrefillChunk();
  } else if (action === 'warmup') {
    config.warmup = config.warmup !== false;
    if (config.warmup === false) { config.warmupKey = ''; config.warmupPending = ''; config.warmupPendingAt = 0; }
    saveConfig();
  } else if (action === 'mlm') {
    const t = await promptText('Max loaded models (1 = swap on demand):', String(Number(config.maxLoadedModels) || 1),
      (x) => /^\d+$/.test(x) && Number(x) >= 1 ? null : 'enter an integer >= 1');
    if (t !== undefined) { config.maxLoadedModels = Number(t); saveConfig(); }
  } else if (action === 'qts') {
    const t = await promptText('Queue timeout seconds for model swaps (0 = server default 60):', String(Number(config.queueTimeoutS) || 0),
      (x) => /^\d+$/.test(x) ? null : 'enter a non-negative integer');
    if (t !== undefined) { config.queueTimeoutS = Number(t); saveConfig(); }
  } else if (action === 'draft') {
    await pickDraftTuning();
  } else if (action === 'kvgrow') {
    config.kvGrow = config.kvGrow === false;
    saveConfig();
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
  } // end for(;;) — Ctrl-C re-renders Advanced instead of escaping to the main menu
}

// ---------------------------------------------------------------------------
// Config presets — named snapshots of the engine settings + bench results
// ---------------------------------------------------------------------------
// Distinct from the models.ini "model preset" (multi-model serving): a config
// preset stores the whole launch setup (model, drafter, ctx, vision, MoE/PLE
// tuning…) so setups can be switched quickly, benched, and compared.

const PRESET_FILE = path.join(CONFIG_DIR, 'presets.json');

const PRESET_KEYS = [
  'modelPath', 'drafter', 'drafterPath', 'contextSize', 'quant',
  'vision', 'visionDirs', 'visionPath', 'visionQuant', 'embedHost',
  'kvHostBudget', 'kvDisk', 'prefillChunk', 'warmup',
  'spillMode', 'moeHostBudget', 'draftTokens', 'minConfidence',
  'pleIo', 'pleCache', 'kvGrow', 'vramBudget',
  'modelsPreset', 'maxLoadedModels', 'queueTimeoutS',
  'thinkingReserve', 'thinkingGuard', 'extraArgs', 'host', 'port',
];

function snapshotConfig() {
  const snap = {};
  for (const k of PRESET_KEYS) snap[k] = config[k];
  return snap;
}

// True when two config snapshots carry the same preset-relevant values.
function configsEqual(a, b) {
  for (const k of PRESET_KEYS) {
    if (JSON.stringify(a?.[k] ?? null) !== JSON.stringify(b?.[k] ?? null)) return false;
  }
  return true;
}

function applyPresetConfig(snap) {
  for (const k of PRESET_KEYS) if (k in snap) config[k] = snap[k];
  saveConfig();
}

// Loads the preset store. No auto-seeding: a "current" entry only exists in
// the menu when the live config differs from every saved preset (see
// cmdPresets), and a stale auto-seeded "Current setup" that merely mirrors
// the live config is migrated away.
function ensurePresetStore() {
  try {
    const raw = JSON.parse(fs.readFileSync(PRESET_FILE, 'utf8'));
    if (Array.isArray(raw.presets)) {
      if (!raw.best) raw.best = null;
      let changed = false;
      const live = snapshotConfig();
      const kept = raw.presets.filter((p) => !(p.name === 'Current setup' && configsEqual(p.config, live)));
      if (kept.length !== raw.presets.length) { raw.presets = kept; changed = true; }
      // A fastest record pointing at a since-deleted preset is a ghost —
      // re-attribute it to a preset with the same config, else drop it.
      if (raw.best && !raw.presets.some((p) => p.name === raw.best.name)) {
        const match = raw.presets.find((p) => configsEqual(p.config, raw.best.config));
        if (match) raw.best.name = match.name;
        else raw.best = null;
        changed = true;
      }
      if (changed) {
        try { fs.writeFileSync(PRESET_FILE, JSON.stringify(raw, null, 2)); } catch { /* best effort */ }
      }
      return raw;
    }
  } catch { /* missing or corrupt */ }
  return { presets: [], best: null };
}

function savePresetStore(store) {
  try {
    fs.mkdirSync(CONFIG_DIR, { recursive: true });
    fs.writeFileSync(PRESET_FILE, JSON.stringify(store, null, 2));
  } catch (e) { console.log(yellow('Could not save presets: ' + e.message)); }
}

function findPresetByName(store, name) {
  const n = String(name || '').trim().toLowerCase();
  return store.presets.some((p) => p.name.toLowerCase() === n);
}

// One line describing what a preset actually changes at startup.
function presetSummary(p) {
  const snap = (p && p.config) || {};
  const model = snap.modelsPreset
    ? `preset:${path.basename(snap.modelsPreset)}`
    : (snap.modelPath ? path.basename(path.dirname(expand(snap.modelPath))) : 'no model');
  const parts = [
    model,
    `ctx=${ctxSpec(snap.contextSize || 0)}`,
    `vision=${snap.vision || 'auto'}`,
    `drafter=${snap.drafter || 'none'}`,
  ];
  if (snap.moeHostBudget) parts.push(`moe=${snap.moeHostBudget}`);
  if (snap.spillMode) parts.push(`spill=${snap.spillMode}`);
  if (snap.quant) parts.push(snap.quant);
  return parts.join(' · ');
}

// Bench record → display string ('' when never benched): average plus the
// decode/prefill speeds, so the menu shows all three at a glance.
function presetBenchLine(b) {
  if (!b) return '';
  const d = b.decodeTokS || 0;
  const p = b.prefillTokS || 0;
  const avg = d > 0 && p > 0 ? (d + p) / 2 : (d || p);
  const parts = [];
  if (avg > 0) parts.push(`avg ${avg.toFixed(1)} tok/s`);
  if (d > 0) parts.push(`dec ${d.toFixed(1)}`);
  if (p > 0) parts.push(`pre ${p.toFixed(1)}`);
  const when = b.at ? new Date(b.at).toISOString().slice(0, 10) : '';
  const head = `${b.suite ? b.suite + ': ' : ''}${parts.join(' · ') || 'ran'}`;
  return when ? `${head} (${when})` : head;
}

function benchScore(b) {
  if (!b) return -1;
  return (b.decodeTokS || 0) * 10 + (b.prefillTokS || 0);
}

// Track the fastest setup ever benched; the presets menu offers it as ⚡.
// When the benched config matches a saved preset, the record is attributed
// to that preset — the menu tags the preset instead of showing a ghost
// "current setup" entry.
function noteBestBench(store, name, configSnap, bench) {
  if (!bench || benchScore(bench) <= benchScore(store.best && store.best.bench)) return false;
  const match = store.presets.find((p) => configsEqual(p.config, configSnap));
  store.best = { name: match ? match.name : name, config: configSnap, bench, updatedAt: Date.now() };
  return true;
}

// Pull throughput numbers out of a `seppia bench --json` report. The schema
// isn't contractual, so scan numeric leaves whose key smells like speed.
function extractBenchMetrics(report) {
  const found = [];
  const walk = (node, key) => {
    if (node && typeof node === 'object') {
      for (const [k, v] of Object.entries(node)) walk(v, k);
      return;
    }
    if (typeof node === 'number' && key && /tok(en)?[_/\-]?s|tps|throughput|speed/i.test(key)) {
      found.push([key, node]);
    }
  };
  walk(report, '');
  const pick = (re) => {
    const hit = found.find(([k]) => re.test(k));
    return hit ? hit[1] : 0;
  };
  return {
    decodeTokS: pick(/decode|gen(?!uine)|output|completion/i) || pick(/tok(en)?[_/\-]?s|tps|throughput/i),
    prefillTokS: pick(/prefill|prompt|input/i),
  };
}

async function renamePreset(p) {
  const old = p.name;
  const name = await promptText('Preset name:', p.name, (x) => x.trim() ? null : 'name required');
  if (!name) return false;
  p.name = name.trim();
  p.updatedAt = Date.now();
  if (config.activePreset === old) { config.activePreset = p.name; saveConfig(); }
  return true;
}

async function deletePreset(p) {
  const ok = await pick(`Delete preset "${p.name}"?`, [
    { label: 'Delete', value: 'yes' },
    { label: 'Keep', value: 'no' },
  ], { current: 'no' });
  return ok === 'yes';
}

// Bench a preset without disturbing the saved config: apply → bench → restore.
async function benchPreset(p) {
  const saved = snapshotConfig();
  const savedActive = config.activePreset;
  applyPresetConfig(p.config);
  config.activePreset = p.name;
  try {
    const res = await cmdBench([], { capture: true });
    if (res && res.bench) {
      p.bench = res.bench;
      p.updatedAt = Date.now();
      console.log(green(`Preset benched — ${presetBenchLine(res.bench)}`));
      return res.bench;
    }
    console.log(yellow('No bench result captured.'));
    return null;
  } finally {
    applyPresetConfig(saved);
    config.activePreset = savedActive;
    saveConfig();
  }
}

// Bench the *current* config and file the result under a preset + the best.
async function benchCurrentSetup() {
  const res = await cmdBench([], { capture: true });
  if (!res || !res.bench) {
    console.log(yellow('No bench result captured.'));
    return;
  }
  console.log(green(`Bench done — ${presetBenchLine(res.bench)}`));
  const store = ensurePresetStore();
  const items = store.presets.map((p) => ({
    label: p.name + (p.name === config.activePreset ? ' (current)' : ''),
    description: presetSummary(p),
    value: p.id,
  }));
  items.push({ label: '(fastest record only)', description: 'no preset keeps the result', value: '' });
  const activeId = (store.presets.find((p) => p.name === config.activePreset) || {}).id;
  const v = await pick('Save this result to…', items, { current: activeId });
  let destName = 'current setup';
  if (v) {
    const p = store.presets.find((x) => x.id === v);
    if (p) { p.bench = res.bench; p.updatedAt = Date.now(); destName = p.name; }
  }
  if (noteBestBench(store, destName, snapshotConfig(), res.bench)) {
    console.log(green(`New fastest setup recorded (${destName}).`));
  }
  savePresetStore(store);
}

async function cmdPresets() {
  if (!isTTY) {
    // Non-interactive: just list what's stored (menus need a terminal).
    const store = ensurePresetStore();
    const rows = [];
    if (store.best) rows.push({ name: `Fastest — ${store.best.name}`, p: store.best, bench: store.best.bench });
    for (const p of store.presets) rows.push({ name: p.name, p, bench: p.bench });
    for (const r of rows) {
      console.log(`${r.name} — ${presetSummary(r.p)}${r.bench ? ' — ' + presetBenchLine(r.bench) : ''}`);
    }
    if (!rows.length) console.log('(no presets yet)');
    return;
  }
  for (;;) {
    const store = ensurePresetStore();
    const activeId = (store.presets.find((p) => p.name === config.activePreset) || {}).id;
    const items = [{ label: 'Done', value: '__done__' }];
    // The fastest record gets its own entry only when it isn't one of the
    // saved presets (otherwise that preset is tagged yellow below).
    if (store.best && !store.presets.some((p) => p.name === store.best.name)) {
      items.push({
        label: `⚡ Fastest — ${store.best.name}`,
        color: 'yellow',
        description: [presetBenchLine(store.best.bench), presetSummary(store.best)].filter(Boolean).join(' · '),
        value: '__best__',
      });
    }
    store.presets.forEach((p, i) => {
      const isCurrent = p.name === config.activePreset;
      const isFastest = store.best && store.best.name === p.name;
      items.push({
        label: `${i + 1}) ${p.name}`,
        color: isCurrent ? 'green' : isFastest ? 'yellow' : undefined,
        description: [
          isCurrent ? 'current' : '',
          isFastest ? '⚡ fastest' : '',
          presetBenchLine(p.bench),
          presetSummary(p),
        ].filter(Boolean).join(' · '),
        value: p.id,
      });
    });
    const live = snapshotConfig();
    const dirty = !store.presets.some((p) => configsEqual(p.config, live));
    if (dirty) {
      items.push({
        label: 'current — unsaved changes',
        color: 'magenta',
        description: presetSummary({ config: live }),
        value: '__current__',
      });
    }
    if (!dirty) items.push({ label: 'Save current setup…', description: 'snapshot the live config as a preset', value: '__save__' });
    items.push({ label: 'Bench current setup…', description: 'throughput run, saved next to a preset', value: '__bench__' });
    const choice = await pick(
      `Config presets${config.activePreset ? ` · current: ${config.activePreset}` : ''}`,
      items,
      {
        current: activeId,
        footer: 'F2 renames the highlighted preset',
        f2: async (item) => {
          if (!item.value || String(item.value).startsWith('__')) return;
          const p = store.presets.find((x) => x.id === item.value);
          if (!p) return;
          if (await renamePreset(p)) {
            savePresetStore(store);
            item.label = `${store.presets.indexOf(p) + 1}) ${p.name}`;
            console.log(green(`Renamed to "${p.name}".`));
          }
        },
      },
    );
    if (!choice || choice === '__done__') return;
    if (choice === '__save__') {
      const name = await promptText('Preset name:', `Preset ${store.presets.length + 1}`,
        (x) => (x.trim() && !findPresetByName(store, x)) ? null : 'name required (must be unique)');
      if (!name) continue;
      const p = {
        id: crypto.randomBytes(4).toString('hex'),
        name: name.trim(),
        createdAt: Date.now(),
        updatedAt: Date.now(),
        config: snapshotConfig(),
        bench: null,
      };
      store.presets.push(p);
      savePresetStore(store);
      const benchNow = await pick(`Saved "${p.name}". Bench it now?`, [
        { label: 'Bench now', description: 'measures throughput, stores the result here', value: 'yes' },
        { label: 'Later', value: 'no' },
      ], { current: 'no' });
      if (benchNow === 'yes') {
        const b = await benchPreset(p);
        if (b && noteBestBench(store, p.name, p.config, b)) console.log(green('New fastest setup recorded.'));
        savePresetStore(store);
      }
      continue;
    }
    if (choice === '__current__') {
      const act = await pick('Current setup (unsaved changes)', [
        { label: 'Save as new preset…', value: 'new' },
        { label: 'Overwrite a preset…', description: 'copy the live config into an existing one', value: 'over' },
        { label: 'Back', value: '__back__' },
      ]);
      if (act === 'new') {
        const name = await promptText('Preset name:', `Preset ${store.presets.length + 1}`,
          (x) => (x.trim() && !findPresetByName(store, x)) ? null : 'name required (must be unique)');
        if (!name) continue;
        store.presets.push({
          id: crypto.randomBytes(4).toString('hex'),
          name: name.trim(),
          createdAt: Date.now(),
          updatedAt: Date.now(),
          config: snapshotConfig(),
          bench: null,
        });
        savePresetStore(store);
        console.log(green(`Saved "${name.trim()}".`));
      } else if (act === 'over') {
        const v = await pick('Overwrite which preset?', store.presets.map((p) => ({
          label: p.name, description: presetSummary(p), value: p.id,
        })));
        const t = store.presets.find((x) => x.id === v);
        if (t) {
          t.config = snapshotConfig();
          t.updatedAt = Date.now();
          savePresetStore(store);
          console.log(green(`Updated "${t.name}" from the live config.`));
        }
      }
      continue;
    }
    if (choice === '__bench__') { await benchCurrentSetup(); continue; }
    // A concrete preset (or the fastest record).
    let p = null;
    if (choice === '__best__') {
      p = { id: '__best__', name: store.best.name, config: store.best.config, bench: store.best.bench };
    } else {
      p = store.presets.find((x) => x.id === choice);
    }
    if (!p) continue;
    const act = await pick(`Preset "${p.name}"`, [
      { label: 'Start server with this preset', description: 'applies the config, then starts + watches', value: 'start' },
      { label: 'Apply only', description: 'copy into the live config, do not start', value: 'apply' },
      { label: 'Bench this preset', description: p.bench ? `last: ${presetBenchLine(p.bench)}` : 'never benched', value: 'bench' },
      ...(p.id === '__best__' ? [] : [
        { label: 'Rename… (or press F2 in the list)', value: 'rename' },
        { label: 'Update from current config', value: 'update' },
        { label: 'Delete', value: 'delete' },
      ]),
      { label: 'Back', value: '__back__' },
    ]);
    if (!act || act === '__back__') continue;
    if (act === 'start') {
      applyPresetConfig(p.config);
      config.activePreset = p.name;
      saveConfig();
      // A running server would just be adopted as-is — stop it so the preset
      // config is what actually comes up.
      if (await probeServer()) {
        await stopServer();
        await new Promise((r) => setTimeout(r, 1500));
      }
      const ok = await startServer();
      if (!ok) { process.exitCode = 1; continue; }
      if (!DRY_RUN) {
        let outcome = '';
        for (let i = 0; i < 3; i++) {
          outcome = await watchStartup();
          if (outcome !== 'retry') break;
        }
        if (outcome !== 'ready') {
          console.log(yellow(`Server did not come up (${outcome || 'retries exhausted'}).`));
          process.exitCode = 1;
          continue;
        }
      }
      if (DRY_RUN) continue;
      // Same contract as the normal start flow: once the server is healthy the
      // coding agent comes up — not another menu.
      syncCopilotEntry();
      await launchAiCli();
      return true; // full flow done — callers back out instead of re-showing menus
    }
    if (act === 'apply') {
      applyPresetConfig(p.config);
      config.activePreset = p.name;
      saveConfig();
      console.log(green(`Applied "${p.name}" — next start uses it.`));
      continue;
    }
    if (act === 'bench') {
      const b = await benchPreset(p);
      if (b) {
        if (p.id === '__best__') store.best.bench = b; // refresh the record itself
        else if (noteBestBench(store, p.name, p.config, b)) console.log(green('New fastest setup recorded.'));
        savePresetStore(store);
      }
      continue;
    }
    if (act === 'rename') {
      if (await renamePreset(p)) { savePresetStore(store); console.log(green('Renamed.')); }
      continue;
    }
    if (act === 'update') {
      p.config = snapshotConfig();
      p.updatedAt = Date.now();
      savePresetStore(store);
      console.log(green('Preset updated from the current config.'));
      continue;
    }
    if (act === 'delete') {
      if (await deletePreset(p)) {
        store.presets = store.presets.filter((x) => x.id !== p.id);
        // A fastest record pointing at this preset is now stale — drop it so
        // the ghost entry doesn't linger in the menu.
        if (store.best && store.best.name === p.name) store.best = null;
        if (config.activePreset === p.name) { config.activePreset = ''; saveConfig(); }
        savePresetStore(store);
        console.log(green('Preset deleted.'));
      }
      continue;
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
// seppi update — install / update the seppia binary (cu134/cu128 aware)
// ---------------------------------------------------------------------------

function httpsGetJson(urlString) {
  return new Promise((resolve, reject) => {
    const req = https.get(urlString, { headers: { 'User-Agent': 'seppi', Accept: 'application/vnd.github+json' } }, (res) => {
      let body = '';
      res.on('data', (d) => { body += d; });
      res.on('end', () => {
        if (res.statusCode !== 200) { res.resume(); reject(new Error('HTTP ' + res.statusCode)); return; }
        try { resolve(JSON.parse(body)); } catch (e) { reject(e); }
      });
    });
    req.on('error', reject);
    req.setTimeout(15000, () => req.destroy(new Error('timeout')));
  });
}

async function downloadText(url) {
  try {
    const res = await httpsGetText(url);
    return res;
  } catch { return ''; }
}

function httpsGetText(urlString) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlString);
    const req = https.get(u, { headers: { 'User-Agent': 'seppi' } }, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        res.resume();
        resolve(httpsGetText(res.headers.location));
        return;
      }
      if (res.statusCode !== 200) { res.resume(); reject(new Error('HTTP ' + res.statusCode)); return; }
      let body = '';
      res.on('data', (d) => { body += d; });
      res.on('end', () => resolve(body));
    });
    req.on('error', reject);
    req.setTimeout(20000, () => req.destroy(new Error('timeout')));
  });
}

function downloadFile(url, dest) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const req = https.get(u, { headers: { 'User-Agent': 'seppi' } }, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        res.resume();
        downloadFile(res.headers.location, dest).then(resolve, reject);
        return;
      }
      if (res.statusCode !== 200) { res.resume(); reject(new Error('HTTP ' + res.statusCode)); return; }
      const total = parseInt(res.headers['content-length'] || '0', 10);
      const out = fs.createWriteStream(dest);
      let received = 0;
      let lastPct = -1;
      res.on('data', (d) => {
        received += d.length;
        if (total) {
          const pct = Math.floor((received / total) * 20);
          if (pct !== lastPct) {
            lastPct = pct;
            process.stdout.write(`\r  ${(received / 1e6).toFixed(0)} MB / ${(total / 1e6).toFixed(0)} MB (${pct * 5}%)`);
          }
        }
      });
      res.pipe(out);
      out.on('finish', () => { process.stdout.write('\n'); resolve(); });
      out.on('error', reject);
    });
    req.on('error', reject);
  });
}

// NVIDIA driver's CUDA level -> the cu variant upstream installers pick.
// Newer drivers (R570+/CUDA 13) print "CUDA UMD Version:" instead of the
// legacy "CUDA Version:" — match both (upstream PR #518). Override order:
// --cuda flag/SEPPIA_CUDA env/config cudaVariant > detection > cu128.
function detectCudaVariant() {
  const override = String(process.env.SEPPIA_CUDA || config.cudaVariant || '').trim().toLowerCase();
  if (override === 'cu134' || override === 'cu128') return override;
  try {
    const r = spawnSync('nvidia-smi', { encoding: 'utf8', timeout: 8000, windowsHide: true });
    const m = String(r.stdout || '').match(/CUDA(?:\s+UMD)?\s+Version:\s*(\d+)/);
    return m && parseInt(m[1], 10) >= 13 ? 'cu134' : 'cu128';
  } catch { return 'cu128'; }
}

// Install root for a fresh install — the same place the upstream installer and
// the seppia-runner extension use: %LOCALAPPDATA%\seppia on Windows, ~/.local
// elsewhere. Archives carry a bin/ folder, which findSeppiaExe already probes.
function resolveInstallRoot() {
  if (IS_WIN && process.env.LOCALAPPDATA) return path.join(process.env.LOCALAPPDATA, 'seppia');
  return path.join(os.homedir(), '.local');
}

// This platform's archive for the CUDA variant: the variant first, then the
// unsuffixed legacy archive (aliases cu128), then any other cu build.
function pickReleaseAsset(rel, variant) {
  const osPart = IS_WIN ? 'windows' : 'linux';
  const ext = IS_WIN ? 'zip' : 'tar\\.gz';
  const assets = (Array.isArray(rel.assets) ? rel.assets : []).filter((a) => a && a.name && a.browser_download_url);
  const pat = (tail) => new RegExp(`^seppia-${osPart}-x86_64${tail}\\.${ext}$`, 'i');
  return assets.find((a) => pat(`-${variant}`).test(a.name))
    || (variant === 'cu128' ? assets.find((a) => pat('').test(a.name)) : undefined)
    || assets.find((a) => pat('-cu\\d+').test(a.name));
}

// Download the release archive, verify it against SHA256SUMS.txt, and extract
// it into installRoot (the archives carry a bin/ folder). Resolves to the
// installed binary's path; rejects on any failure.
async function fetchAndInstallRelease(rel, installRoot) {
  const variant = detectCudaVariant();
  const asset = pickReleaseAsset(rel, variant);
  if (!asset) throw new Error(`no ${variant} archive for this platform in the release`);
  const dlDir = path.join(CONFIG_DIR, 'update');
  fs.mkdirSync(dlDir, { recursive: true });
  const dest = path.join(dlDir, asset.name);
  console.log(`Downloading ${asset.name} …`);
  try {
    await downloadFile(asset.browser_download_url, dest);
  } catch (e) {
    fs.rmSync(dest, { force: true });
    throw new Error('download failed: ' + e.message);
  }
  // Verify against the release's SHA256SUMS.txt when available.
  const sums = (Array.isArray(rel.assets) ? rel.assets : []).find((a) => a && a.name === 'SHA256SUMS.txt');
  if (sums && sums.browser_download_url) {
    const text = await downloadText(sums.browser_download_url);
    const line = text.split(/\r?\n/).map((l) => l.trim()).find((l) => l.split(/\s+/).pop() === asset.name);
    const expected = line ? line.split(/\s+/)[0].toLowerCase() : '';
    if (expected) {
      const actual = crypto.createHash('sha256').update(fs.readFileSync(dest)).digest('hex');
      if (actual !== expected) {
        fs.rmSync(dest, { force: true });
        throw new Error('SHA256 mismatch — download discarded');
      }
      console.log(green('SHA256 verified.'));
    }
  }
  fs.mkdirSync(installRoot, { recursive: true });
  if (IS_WIN) {
    const r = spawnSync('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command',
      `Expand-Archive -LiteralPath '${dest.replace(/'/g, "''")}' -DestinationPath '${installRoot.replace(/'/g, "''")}' -Force`],
      { stdio: 'inherit' });
    if (r.status !== 0) { fs.rmSync(dest, { force: true }); throw new Error('extraction failed'); }
  } else {
    const r = spawnSync('tar', ['-xzf', dest, '-C', installRoot], { stdio: 'inherit' });
    if (r.status !== 0) { fs.rmSync(dest, { force: true }); throw new Error('extraction failed'); }
  }
  fs.rmSync(dest, { force: true });
  const bin = path.join(installRoot, 'bin', IS_WIN ? 'seppia.exe' : 'seppia');
  if (!fs.existsSync(bin)) throw new Error(`archive extracted but ${bin} is missing`);
  return bin;
}

// `seppi update [--check] [-y]` — report or perform the install/update. With
// no seppia on the machine it installs the latest release instead of failing.
async function cmdUpdate(argv) {
  const yes = argv.includes('-y') || argv.includes('--yes');
  const checkOnly = argv.includes('--check') || argv.includes('-c');
  const exe = findSeppiaExe();
  const installed = exe ? seppiaVersion(exe) : '';
  let rel;
  try {
    rel = await httpsGetJson('https://api.github.com/repos/sfumato-ai/seppia/releases/latest');
  } catch (e) {
    console.error('Could not check GitHub releases: ' + e.message);
    process.exitCode = 1;
    return;
  }
  const latest = String(rel.tag_name || '').replace(/^v/, '');
  if (!latest) { console.error('Release has no tag.'); process.exitCode = 1; return; }
  const variant = detectCudaVariant();
  console.log(exe
    ? `Installed: ${installed || 'unknown version'} at ${exe}`
    : 'Installed: no seppia binary found on this machine');
  console.log(`Latest release: v${latest} · CUDA variant: ${variant} (override: SEPPIA_CUDA env, config cudaVariant)`);
  if (checkOnly) {
    if (!exe) console.log(yellow('seppia is not installed — run `seppi update` to download and install it.'));
    else if (installed && versionAtLeast(installed, latest)) console.log(green('Already up to date.'));
    else console.log(yellow(`Update available — run \`seppi update\` to install v${latest}.`));
    return;
  }
  if (!exe) {
    // Nothing installed: offer to download and install the latest release.
    if (!yes && !isTTY) {
      console.error('Non-interactive: re-run with -y to download and install.');
      process.exitCode = 1;
      return;
    }
    if (!yes) {
      const go = await pick('seppia is not installed', [
        { label: `Install seppia v${latest}`, description: (pickReleaseAsset(rel, variant) || {}).name || 'latest release', value: 'go' },
        { label: 'Cancel', value: 'no' },
      ], { current: 'go' });
      if (go !== 'go') return;
    }
    try {
      const bin = await fetchAndInstallRelease(rel, resolveInstallRoot());
      invalidateEngineCache();
      console.log(green(`Installed seppia v${latest} → ${bin}`));
      console.log(dim('Seppi finds it automatically — start the server with `seppi`.'));
    } catch (e) {
      console.error('Install failed: ' + e.message);
      process.exitCode = 1;
    }
    return;
  }
  if (installed && versionAtLeast(installed, latest)) {
    console.log(green('Already up to date.'));
    return;
  }
  if (await probeServer()) {
    console.error(yellow(`A server is running on port ${config.port} — refusing to replace a binary in use.`));
    console.error(yellow('Stop it first (`seppi stop`), then re-run `seppi update`.'));
    process.exitCode = 1;
    return;
  }
  if (!yes && !isTTY) {
    console.error('Non-interactive: re-run with -y to download and install.');
    process.exitCode = 1;
    return;
  }
  if (!yes) {
    const go = await pick(`Update seppia ${installed || '?'} → ${latest}?`, [
      { label: 'Download & install', value: 'go' },
      { label: 'Cancel', value: 'no' },
    ], { current: 'go' });
    if (go !== 'go') return;
  }
  try {
    // Existing install: extract over its own root (parent of the bin dir).
    const bin = await fetchAndInstallRelease(rel, path.dirname(path.dirname(exe)));
    invalidateEngineCache();
    let now = '?';
    try {
      const r = spawnSync(bin, ['--version'], { encoding: 'utf8', timeout: 10000, windowsHide: true });
      now = String(r.stdout || '').trim();
    } catch { /* ignore */ }
    console.log(green(`Updated to ${now}. Start the server as usual (seppi).`));
  } catch (e) {
    console.error('Update failed: ' + e.message);
    process.exitCode = 1;
  }
}

// ---------------------------------------------------------------------------
// Engine status: installed version, update check, install — shared by the
// menus, `seppi status`, and `seppi update`.
// ---------------------------------------------------------------------------

// Menus re-render on every keypress, so the exe/version probes are cached and
// warmed in the background at startup (warmVersionInfo).
let engineExeCache; // undefined = not probed yet; null = not found

function engineExe() {
  if (engineExeCache === undefined) engineExeCache = findSeppiaExe();
  return engineExeCache;
}

// Drop the cached probes after an install/update so the next read re-probes.
function invalidateEngineCache() {
  seppiaVersionCache = undefined;
  engineExeCache = undefined;
}

// Async --version probe filling seppiaVersionCache without blocking a render.
function probeEngineVersionAsync() {
  const exe = engineExe();
  if (!exe || seppiaVersionCache !== undefined) return;
  execFile(exe, ['--version'], { timeout: 10000, windowsHide: true }, (err, stdout) => {
    if (err) return;
    const m = String(stdout).match(/(\d+\.\d+(?:\.\d+)?)/);
    if (m && seppiaVersionCache === undefined) seppiaVersionCache = m[1];
    pokeUi();
  });
}

// Latest release, fetched in the background: null = pending, false = failed,
// otherwise { tag, url }. The promise is shared so `seppi status` can await
// the same in-flight request instead of firing a second one.
let latestRelease = null;
let latestReleasePromise = null;
function refreshLatestRelease() {
  if (!latestReleasePromise) {
    latestReleasePromise = httpsGetJson('https://api.github.com/repos/sfumato-ai/seppia/releases/latest')
      .then((rel) => {
        latestRelease = {
          tag: String(rel.tag_name || '').replace(/^v/, '').replace(/[-+].*$/, ''),
          url: String(rel.html_url || 'https://github.com/sfumato-ai/seppia/releases'),
        };
        pokeUi();
      })
      .catch(() => { latestRelease = false; pokeUi(); });
  }
  return latestReleasePromise;
}

// seppi's own releases (Sait-t/seppi): same background pattern as the engine
// check. null = pending, false = failed, else { tag, zipUrl }.
let seppiRelease = null;
function refreshSeppiRelease() {
  httpsGetJson('https://api.github.com/repos/Sait-t/seppi/releases/latest')
    .then((rel) => {
      const zip = (Array.isArray(rel.assets) ? rel.assets : [])
        .find((a) => a && /\.zip$/i.test(String(a.name || '')) && a.browser_download_url);
      seppiRelease = {
        tag: String(rel.tag_name || '').replace(/^v/, ''),
        zipUrl: zip ? zip.browser_download_url : '',
      };
      pokeUi();
    })
    .catch(() => { seppiRelease = false; pokeUi(); });
}

function warmVersionInfo() {
  probeEngineVersionAsync();
  refreshLatestRelease();
  refreshSeppiRelease();
}

// True when running as the packaged single-file exe (self-update replaces it).
// Under `node seppi.mjs` the exec path is node itself, so this stays false.
const IS_PACKAGED = /seppi(\.exe)?$/i.test(process.execPath);

// One-line self-update status for menus: current version + newest release.
function seppiSelfLine() {
  if (!IS_PACKAGED) return 'running from source — no packaged exe to update';
  const rel = seppiRelease && seppiRelease !== false ? seppiRelease : null;
  if (!rel) return `seppi ${VERSION}` + (seppiRelease === null ? ' · checking…' : '');
  if (!rel.tag) return `seppi ${VERSION}`;
  return versionAtLeast(VERSION, rel.tag)
    ? `seppi ${VERSION} (up to date)`
    : `seppi ${VERSION} → ${rel.tag} available`;
}

// One-line engine status for menus: installed version + update state.
function engineLine() {
  const exe = engineExe();
  if (!exe) return 'not installed — Seppi can download and install it';
  const v = seppiaVersion(exe) || 'unknown version';
  const rel = latestRelease && latestRelease !== false ? latestRelease : null;
  if (!rel) return `seppia ${v}` + (latestRelease === null ? ' · checking for updates…' : '');
  return versionAtLeast(v, rel.tag) ? `seppia ${v} (up to date)` : `seppia ${v} → ${rel.tag} available`;
}

// Installed engine version for `seppi status` — uses the cache when warm,
// otherwise one --version call (never blocks longer than that).
async function engineStatus() {
  const exe = engineExe();
  if (!exe) return { exe: null, version: '' };
  if (seppiaVersionCache !== undefined) return { exe, version: seppiaVersionCache };
  const version = await new Promise((resolve) => {
    execFile(exe, ['--version'], { timeout: 10000, windowsHide: true }, (err, stdout) => {
      const m = !err && String(stdout).match(/(\d+\.\d+(?:\.\d+)?)/);
      seppiaVersionCache = m ? m[1] : '';
      resolve(seppiaVersionCache);
    });
  });
  return { exe, version };
}

function openUrl(url) {
  try {
    if (IS_WIN) {
      spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command',
        `Start-Process '${url.replace(/'/g, "''")}'`], { detached: true, stdio: 'ignore' }).unref();
    } else if (process.platform === 'darwin') {
      spawn('open', [url], { detached: true, stdio: 'ignore' }).unref();
    } else {
      spawn('xdg-open', [url], { detached: true, stdio: 'ignore' }).unref();
    }
  } catch { /* no browser opener available */ }
}

// The engine menu: see the installed version, check for updates, install or
// update — the CLI counterpart of the extension's status-bar entry.
async function engineMenu() {
  const exe = engineExe();
  const v = exe ? (seppiaVersion(exe) || 'unknown version') : '';
  const rel = latestRelease && latestRelease !== false ? latestRelease : null;
  console.log(exe ? `seppia ${v} — ${exe}` : 'seppia is not installed on this machine.');
  if (rel) console.log(`Latest release: ${rel.tag} — ${rel.url}`);
  const items = [];
  if (!exe) {
    items.push({ label: `Install seppia${rel ? ' v' + rel.tag : ''}…`, description: 'download the latest release from GitHub', value: 'install' });
  } else if (rel && !versionAtLeast(v, rel.tag)) {
    items.push({ label: `Update seppia → v${rel.tag}`, description: 'download, verify, and install over the current binary', value: 'update' });
  }
  items.push({ label: 'Check for updates', description: 'compare against GitHub (no download)', value: 'check' });
  items.push({ label: 'Open release page', description: 'in the browser', value: 'page' });
  items.push({ label: 'Back', value: '__back__' });
  const act = await pick('Seppia engine', items);
  if (!act || act === '__back__') return;
  if (act === 'page') { openUrl(rel ? rel.url : 'https://github.com/sfumato-ai/seppia/releases'); return; }
  if (act === 'check') { await cmdUpdate(['--check']); return; }
  if (act === 'install' || act === 'update') await cmdUpdate([]);
}

// Self-update: replace the packaged seppi exe with the newest release's.
// The running process keeps its old code until restarted — the rename-then-
// copy swap is what makes replacing a live exe possible on Windows.
// Download a release zip and swap it in place of the running exe (shared by
// "update" and "roll back"). Keeps the previous exe as .old-<version>.
async function installSeppiRelease(rel) {
  const dlDir = path.join(CONFIG_DIR, 'update');
  fs.mkdirSync(dlDir, { recursive: true });
  const zipPath = path.join(dlDir, `seppi-${rel.tag}.zip`);
  console.log(`Downloading seppi ${rel.tag}…`);
  try {
    await downloadFile(rel.zipUrl, zipPath);
  } catch (e) {
    console.error('Download failed: ' + e.message);
    process.exitCode = 1;
    return false;
  }
  const extractDir = path.join(dlDir, `seppi-${rel.tag}`);
  fs.mkdirSync(extractDir, { recursive: true });
  const r = spawnSync('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command',
    `Expand-Archive -LiteralPath '${zipPath.replace(/'/g, "''")}' -DestinationPath '${extractDir.replace(/'/g, "''")}' -Force`],
    { stdio: 'inherit' });
  if (r.status !== 0) { console.error('Extraction failed.'); process.exitCode = 1; return false; }
  const newExe = path.join(extractDir, 'seppi.exe');
  if (!fs.existsSync(newExe)) { console.error('Archive did not contain seppi.exe.'); process.exitCode = 1; return false; }
  const target = process.execPath;
  const backup = `${target}.old-${VERSION}`;
  try {
    fs.renameSync(target, backup); // allowed while the exe is running
    fs.copyFileSync(newExe, target);
  } catch (e) {
    try { if (!fs.existsSync(target) && fs.existsSync(backup)) fs.renameSync(backup, target); } catch { /* leave as is */ }
    console.error('Install failed: ' + e.message);
    process.exitCode = 1;
    return false;
  }
  fs.rmSync(zipPath, { force: true });
  fs.rmSync(extractDir, { recursive: true, force: true });
  console.log(green(`Installed seppi ${rel.tag} (${target}). Restart seppi to use it.`));
  console.log(dim(`Previous exe (${VERSION}) kept at ${backup}.`));
  return true;
}

// Released versions, newest first — the rollback picker's source list.
async function fetchSeppiReleases(limit = 12) {
  const rs = await httpsGetJson(`https://api.github.com/repos/Sait-t/seppi/releases?per_page=${limit}`);
  return (Array.isArray(rs) ? rs : []).map((r) => {
    const zip = (Array.isArray(r.assets) ? r.assets : [])
      .find((a) => a && /\.zip$/i.test(String(a.name || '')) && a.browser_download_url);
    return {
      tag: String(r.tag_name || '').replace(/^v/, ''),
      zipUrl: zip ? zip.browser_download_url : '',
      date: String(r.published_at || '').slice(0, 10),
    };
  }).filter((r) => r.tag);
}

async function pickSeppiVersion() {
  let releases;
  try {
    releases = await fetchSeppiReleases();
  } catch (e) {
    console.error('Could not list releases: ' + e.message);
    process.exitCode = 1;
    return;
  }
  if (!releases.length) { console.error('No releases found.'); return; }
  const items = releases.map((r) => ({
    label: `v${r.tag}${r.tag === VERSION ? '  (installed)' : ''}`,
    description: r.tag === VERSION ? 'this is the version you are running' : `${r.date || 'unknown date'} — install this version`,
    value: r.tag,
  }));
  items.push({ label: 'Cancel', value: 'no' });
  const chosen = await pick('Switch seppi version', items, { current: null });
  if (!chosen || chosen === 'no') return;
  if (chosen === VERSION) { console.log(`Already on ${VERSION}.`); return; }
  const rel = releases.find((r) => r.tag === chosen);
  if (!rel || !rel.zipUrl) { console.error('That release has no installer zip.'); process.exitCode = 1; return; }
  await installSeppiRelease(rel);
}

async function cmdSelfUpdate() {
  if (!IS_PACKAGED) {
    console.log('Seppi runs from source here — self-update only applies to the packaged exe.');
    return;
  }
  if (!isTTY) { console.error('Non-interactive: self-update needs a terminal.'); process.exitCode = 1; return; }
  let rel = null;
  try {
    const r = await httpsGetJson('https://api.github.com/repos/Sait-t/seppi/releases/latest');
    const zip = (Array.isArray(r.assets) ? r.assets : [])
      .find((a) => a && /\.zip$/i.test(String(a.name || '')) && a.browser_download_url);
    rel = { tag: String(r.tag_name || '').replace(/^v/, ''), zipUrl: zip ? zip.browser_download_url : '' };
  } catch (e) {
    console.error('Could not check GitHub releases: ' + e.message);
  }
  const updateAvail = !!(rel && rel.tag && rel.zipUrl && !versionAtLeast(VERSION, rel.tag));
  const items = [];
  if (updateAvail) items.push({ label: `Update to ${rel.tag}`, description: 'replaces this exe; restart seppi afterwards', value: 'update' });
  else if (rel && rel.tag) items.push({ label: `Up to date (${VERSION})`, description: 'no newer release', value: 'none' });
  items.push({ label: 'Roll back / switch version…', description: 'install any released version, older included', value: 'rollback' });
  items.push({ label: 'Cancel', value: 'no' });
  const act = await pick('seppi self-update', items, { current: updateAvail ? 'update' : 'rollback' });
  if (act === 'update') { await installSeppiRelease(rel); return; }
  if (act === 'rollback') await pickSeppiVersion();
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
  update      Install or update the seppia binary (--check compares only;
              cu134/cu128 aware; -y skips the prompt)
  bench       Offline throughput bench (smoke|short|code|agent|long|all|v3) [model-path]
  presets     Config presets: save/apply/rename (F2) setups, bench them, see results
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
  --preset P      models.ini path for multi-model serving (seppia >= 0.8.3)
  --cuda V        CUDA variant for updates: cu134|cu128 (default: auto-detect)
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
    else if (a === '--cuda') config.cudaVariant = String(argv[++i] || '').trim();
    else if (a === '--preset') config.modelsPreset = expand(argv[++i] || '');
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
      { label: 'LoRA adapters', description: loraSummary(), value: 'lora' },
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
      { label: 'API type', description: config.apiType, value: 'apitype' },
      {
        label: 'Embed host RAM',
        description: config.embedHost === 'off' ? 'off (--no-embed-host)' : config.embedHost === 'auto' ? 'auto (planner)' : 'on (--embed-host)',
        value: 'embed',
      },
      { label: 'Spill mode', description: config.spillMode || 'auto (server default)', value: 'spill' },
      { label: 'PLE table IO', description: config.pleIo || 'auto (server)', value: 'pleio' },
      { label: 'PLE cache', description: config.pleCache || 'auto (server)', value: 'plecache' },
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
    if (action === 'model') await pickModelEntry();
    else if (action === 'lora') await pickLora();
    else if (action === 'drafter') await pickDrafter();
    else if (action === 'ctx') await pickCtx();
    else if (action === 'host') await pickHost();
    else if (action === 'port') await pickPort();
    else if (action === 'vision') await pickVision();
    else if (action === 'kv') await pickKv();
    else if (action === 'apitype') await pickApiType();
    else if (action === 'embed') await pickEmbedHost();
    else if (action === 'spill') await pickSpillMode();
    else if (action === 'pleio') await pickPleIo();
    else if (action === 'plecache') await pickPleCache();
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
  const { exe, version } = await engineStatus();
  if (!exe) {
    console.log(yellow('seppia engine: not installed — `seppi update` downloads and installs it.'));
    return;
  }
  // Give the background release check a moment to land (it usually already has).
  await Promise.race([refreshLatestRelease(), new Promise((r) => setTimeout(r, 2500))]);
  const rel = latestRelease && latestRelease !== false ? latestRelease : null;
  let tail = '';
  if (rel) {
    tail = version && !versionAtLeast(version, rel.tag)
      ? yellow(` — v${rel.tag} available (run \`seppi update\`)`)
      : dim(' — up to date');
  }
  console.log(`seppia engine: ${version || 'unknown version'} at ${exe}${tail}`);
}

// `seppi serve` — server only: no settings review, no agent launch. Starts the
// server (recovering from VRAM refusals like the normal flow), then follows the
// log until Ctrl-C. The server itself is detached and keeps running.
async function cmdServe() {
  const ok = await startServer();
  if (!ok || DRY_RUN) { if (!ok) process.exitCode = 1; return; }
  let outcome = '';
  for (let i = 0; i < 3; i++) {
    outcome = await watchStartup();
    if (outcome === 'retry') continue;
    break;
  }
  if (outcome === 'dismissed') {
    console.log(yellow('No context fits this GPU — server not running.'));
    process.exitCode = 1;
    return;
  }
  if (outcome === 'retry') {
    // Three watch/restart cycles without a healthy server — following the log
    // would just stare at a dead port.
    console.log(yellow('Server never became healthy after retries — check `seppi logs`.'));
    process.exitCode = 1;
    return;
  }
  if (outcome === 'timeout') console.log(yellow('No health check within 3 minutes — following the log anyway.'));
  console.log(green(`Serving on http://127.0.0.1:${config.port} — Ctrl-C stops following, not the server.`));
  followLog();
}

// `seppi bench [suite] [model-path] [extra flags]` — offline throughput bench,
// mirroring the runner's Run Bench. Engine flags come from the shared builder
// (warmupEngineArgs), so the bench measures what your serve config does.
const BENCH_SUITES = ['v3', 'all', 'smoke', 'short', 'code', 'agent', 'long'];

async function cmdBench(argv, opts = {}) {
  let suite = argv.find((a) => BENCH_SUITES.includes(a));
  const rest = argv.slice();
  if (suite) rest.splice(rest.indexOf(suite), 1);
  let modelPath = expand(config.modelPath || '');
  // Any token that is an existing path (and not the suite name) overrides the
  // configured model for this run — position-insensitive.
  const modelIdx = rest.findIndex((a) => !a.startsWith('-') && !BENCH_SUITES.includes(a) && fs.existsSync(expand(a)));
  if (modelIdx >= 0) {
    modelPath = expand(rest[modelIdx]);
    rest.splice(modelIdx, 1);
  }
  argv = rest;
  if (!fs.existsSync(modelPath)) {
    const models = listModels();
    if (!models.length) { console.error('No models found. Add folders via `seppi config`.'); process.exitCode = 1; return { code: 1, bench: null }; }
    modelPath = models[0].path;
    console.log(yellow(`configured model missing — benching ${models[0].label} instead`));
  }
  if (!suite) {
    if (!isTTY) { console.error('Pass a suite: ' + BENCH_SUITES.join('|')); process.exitCode = 1; return { code: 1, bench: null }; }
    suite = await pick('Benchmark suite', BENCH_SUITES.map((s) => ({
      label: s,
      description: s === 'smoke' ? 'quick sanity run' : s === 'v3' ? 'default suite' : s === 'all' ? 'short + code + agent + long' : undefined,
      value: s,
    })), { current: 'smoke' });
    if (!suite) return { code: 0, bench: null };
  }
  // Pass anything else through to `seppia bench` (--limit, --runs, --concurrency…).
  const passthrough = argv.filter((a) => a !== suite && !['--dry-run', '-n', '-y', '--yes'].includes(a));
  const args = ['bench', ...warmupEngineArgs(modelPath), '--suite', suite, ...passthrough];
  // Capture mode (preset benching): ask seppia for a machine-readable report
  // so the result can be stored next to the preset.
  let jsonFile = '';
  if (opts.capture) {
    jsonFile = path.join(CONFIG_DIR, `bench-${Date.now()}.json`);
    args.push('--json', jsonFile);
  }
  if (DRY_RUN) {
    console.log(yellow('dry run — not starting the bench. Command would be:'));
    console.log(dim('  seppia ' + args.join(' ')));
    return { code: 0, bench: null };
  }
  // Our own entry warmup (if any) owns the GPU until it exits — wait it out.
  await waitForWarmup('bench');
  // Pressing bench IS the intent — no confirm dialogs. Anything holding the
  // GPU gets cleared automatically (piped runs can't ask, so they still
  // refuse rather than kill blindly).
  if (await probeServer()) {
    if (!isTTY) {
      console.error('A server is running on port ' + config.port + ' — bench loads the model itself and will fight it for VRAM. Stop it first (`seppi stop`).');
      process.exitCode = 1;
      return { code: 1, bench: null };
    }
    console.log(yellow('Stopping the server on port ' + config.port + ' — the bench needs the VRAM.'));
    await stopServer();
    await new Promise((r) => setTimeout(r, 1500));
  }
  // An engine can hold VRAM without answering on the port (orphaned warmup
  // child from a previous seppi, hung server) — the bench would fight it.
  const strays = seppiaPids().filter((p) => !(warmupJob && p === warmupJob.child.pid));
  if (strays.length) {
    if (!isTTY) {
      console.error('seppia process(es) ' + strays.join(', ') + ' holding VRAM — stop them before benching.');
      process.exitCode = 1;
      return { code: 1, bench: null };
    }
    console.log(yellow('Stopping seppia process(es) ' + strays.join(', ') + ' — the bench needs the VRAM.'));
    killSeppiaProcesses(strays);
    await new Promise((r) => setTimeout(r, 1500));
  }
  const exe = findSeppiaExe();
  if (!exe) { console.error('Could not find the `seppia` executable.'); process.exitCode = 1; return { code: 1, bench: null }; }
  console.log(cyan(`Benching ${path.basename(modelPath)} — suite=${suite}. The model must fit in VRAM on its own.`));
  const code = await new Promise((resolve) => {
    const child = spawn(exe, args, {
      stdio: 'inherit',
      cwd: path.dirname(path.resolve(modelPath)),
    });
    child.on('error', () => resolve(1));
    child.on('exit', (c) => resolve(c ?? 1));
  });
  let bench = null;
  if (jsonFile) {
    try {
      const report = JSON.parse(fs.readFileSync(jsonFile, 'utf8'));
      bench = { at: Date.now(), suite, ...extractBenchMetrics(report) };
    } catch { /* report missing or unparseable — the bench still ran */ }
    try { fs.unlinkSync(jsonFile); } catch { /* ignore */ }
  }
  if (code !== 0) {
    console.log(yellow('bench exited with code ' + code));
    if (!opts.capture) process.exitCode = code || 1;
  }
  return { code, bench };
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
  // Warm the engine-status probes (installed version + latest release) in the
  // background so the menus and `seppi status` can show them without paying
  // for a network/proc round-trip. `update` does its own checks.
  if (cmd !== 'update') warmVersionInfo();

  const known = new Set(['start', 'serve', 'stop', 'restart', 'status', 'config', 'models', 'ai', 'key', 'logs', 'update', 'bench', 'presets', 'help', '--help', '-h', 'version']);
  let sub = known.has(cmd) ? cmd : '';
  const rest = sub ? argv.slice(1) : argv;
  const flags = applyFlags(rest);
  const yes = flags.includes('-y') || flags.includes('--yes');
  const quiet = flags.includes('-q') || flags.includes('--quiet');

  switch (sub) {
    case 'help': case '--help': case '-h': showHelp(); return;
    case 'version': console.log('seppi ' + VERSION); return;
    case 'status': return cmdStatus();
    case 'update': return cmdUpdate(rest);
    case 'bench': return cmdBench(rest);
    case 'presets': case 'preset': return cmdPresets();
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
  if (!DRY_RUN && await probeServerRetry()) {
    return serverControlMenu(quiet);
  }

  if (!yes && isTTY && !sub) {
    // Park the warm prefix while the user browses menus — the GPU is free right now.
    startEntryWarmup();
    // Show the remembered setup and let the user tweak before starting.
    for (;;) {
      const models = listModels();
      const modelName = config.modelPath ? path.basename(path.dirname(expand(config.modelPath))) : (models[0]?.label ?? '(none)');
      const action = await pick('Ready to start Seppia', [
        {
          label: 'Start with current setup',
          description: `preset=${config.activePreset || '(none)'}  model=${modelName}  drafter=${config.drafter}  ctx-max=${ctxSpec(config.contextSize)}  port=${config.port}`,
          value: 'go',
        },
        {
          label: 'Presets…',
          description: config.activePreset ? `current: ${config.activePreset}` : 'none applied — save / apply / bench setups',
          value: 'presets',
        },
        {
          label: 'Seppia engine',
          get description() { return engineLine(); },
          value: 'engine',
        },
        {
          label: 'Seppi self-update',
          get description() { return seppiSelfLine(); },
          value: 'selfupdate',
        },
        { label: 'Bench current setup…', description: 'throughput run; the result is saved next to a preset', value: 'bench' },
        {
          label: 'KV warmup…',
          get description() { return warmupJob ? 'running — cancel/restart' : (config.warmupKey ? 'prefix parked' : 'start / cancel / restart'); },
          value: 'warmup',
        },
        { label: 'Change settings…', value: 'config' },
        { label: 'Exit', value: 'quit' },
      ], {});
      if (!action || action === 'quit') return;
      if (action === 'presets') { if (await cmdPresets()) return; continue; }
      if (action === 'engine') { await engineMenu(); continue; }
      if (action === 'selfupdate') { await cmdSelfUpdate(); continue; }
      if (action === 'config') { await cmdConfig(); continue; }
      if (action === 'bench') { await benchCurrentSetup(); continue; }
      if (action === 'warmup') { await warmupMenu(); continue; }
      break;
    }
  }

  const ok = await startServer();
  if (!ok) process.exitCode = 1;
  syncCopilotEntry();
  if (!ok || quiet || DRY_RUN) return;
  // Wait until the server actually answers (or catch a VRAM refusal and offer
  // a fitting restart), then hand the terminal to the agent right away. The
  // warm KV prefix was parked at entry (startEntryWarmup), so turn 1 of the
  // agent session restores instead of re-prefilling.
  let ready = false;
  for (let i = 0; i < 3; i++) {
    const outcome = await watchStartup();
    if (outcome === 'retry') continue;
    if (outcome === 'ready') { ready = true; break; }
    // Never hand a dead server to the agent: say why and stop.
    if (outcome === 'timeout') {
      console.log(yellow('Server did not come up within 3 minutes — check `seppi logs`.'));
    }
    process.exitCode = 1;
    return;
  }
  if (!ready) {
    // Retries exhausted without a healthy server — launching the agent here
    // would hand it a dead port, so stop instead.
    console.log(yellow('Server never became healthy — not launching the agent. Check `seppi logs`.'));
    process.exitCode = 1;
    return;
  }
  await launchAiCli();
}

// Shown when the server is already answering: stop / restart / cli / logs.
async function serverControlMenu(quiet) {
  console.log(green(`Seppia server is already running on http://127.0.0.1:${config.port}`));
  syncCopilotEntry();
  for (;;) {
    const action = await pick('Server controls', [
      { label: 'Launch coding agent', description: `server stops when the agent exits: ${config.killServerOnExit ? 'yes' : 'no'}`, value: 'cli' },
      { label: 'Presets…', description: config.activePreset ? `current: ${config.activePreset} — apply to restart the server` : 'save / apply / bench setups', value: 'presets' },
      { label: 'Seppia engine', get description() { return engineLine(); }, value: 'engine' },
      { label: 'Seppi self-update', get description() { return seppiSelfLine(); }, value: 'selfupdate' },
      {
        label: 'KV warmup…',
        get description() { return warmupJob ? 'running — cancel/restart' : (config.warmupKey ? 'prefix parked' : 'start / cancel / restart'); },
        value: 'warmup',
      },
      { label: 'Adjust settings & restart', description: 'change context size, drafter, … and apply to the running server', value: 'adjust' },
      { label: 'Restart server', description: 'stop and start again with current settings', value: 'restart' },
      { label: 'Stop server', description: 'shut it down and exit', value: 'stop' },
      { label: 'Show recent logs', value: 'logs' },
      { label: 'Settings…', value: 'config' },
      { label: 'Exit (leave server running)', value: 'exit' },
    ], {});
    if (!action || action === 'exit') return;
    if (action === 'presets') { if (await cmdPresets()) return; continue; }
    if (action === 'engine') { await engineMenu(); continue; }
    if (action === 'selfupdate') { await cmdSelfUpdate(); continue; }
    if (action === 'warmup') { await warmupMenu(); continue; }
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
