# Seppi

![Seppi demo](docs/demo.gif)

Run `Seppi` in PowerShell (or any terminal) to start your local [Seppia](https://github.com/sfumato-ai/seppia) inference server with an interactive setup — model, drafter, context size, host, API key — then pick which coding agent to use: GitHub Copilot, Claude Code, OpenAI Codex, Gemini CLI, OpenCode, and more. Installed agents are shown bright; missing ones are grayed out. Everything you choose is remembered.

```
PS> Seppi

? Which agent should I use?
❯ copilot      GitHub Copilot CLI ●
  claude       Claude Code
  codex        OpenAI Codex CLI
· gemini       Google Gemini CLI   not installed
· aider        Aider               not installed

Waiting for the server to come up ...ready!
```

## Install

Run the installer from the [latest release](https://github.com/Sait-t/seppi/releases):

```powershell
# Windows (PowerShell — no admin needed)
.\install.ps1
```

The installer:

1. Finds Node.js (installs winget's `OpenJS.NodeJS.LTS` if missing)
2. Compiles `seppi.exe` (single-file, no Node needed at runtime, bundled into the release)
3. Puts `seppi.exe` in `%LOCALAPPDATA%\seppi` and adds it to your PATH
4. Creates the `Seppi` alias so typing `Seppi` in PowerShell just works

If your release asset already contains a prebuilt `seppi.exe`, the installer skips the build step entirely.

### Linux / macOS

```bash
unzip seppi-installer.zip && cd seppi
./scripts/install.sh        # installs ~/.local/bin/seppi (needs Node >= 20)
```

`install.sh` writes a small wrapper that runs `seppi.mjs` with your system Node — no build step, no admin rights.
You can also run it straight from a checkout: `node seppi.mjs`, or `npm link` the package.

Everything works the same: server start/stop (`~/.seppi/server.log`), model discovery from `~/AI/Models`,
vision toggle, and agent detection (`which`-based, plus `~/.local/bin`, `~/.cargo/bin`, `~/go/bin`).

## Usage

| Command | What it does |
| --- | --- |
| `Seppi` | Full flow: start the server with the last-used setup, then pick an AI CLI. When the server is already running you get a control menu (launch CLI, restart, stop, logs, settings) |
| `Seppi start` | Start the server only (remembered settings) |
| `Seppi serve` | Start only the server — no settings review, no agent; follows the log until Ctrl-C |
| `Seppi stop` | Stop the running server |
| `Seppi restart` | Stop + start |
| `Seppi status` | Is it running? |
| `Seppi config` | Settings picker: model, drafter, context size, host, port, API key, exit behavior, advanced |
| `Seppi models` | List detected models |
| `Seppi ai` | Launch a coding agent without touching the server |
| `Seppi key` | Copy / regenerate / set the API key, move the key file |
| `Seppi logs` | Last lines of the server log |
| `Seppi update` | Install or update the seppia binary (`--check` compares only; cu134/cu128 aware) |
| `Seppi presets` | Config presets: save the current setup, apply/rename (F2)/delete, bench a preset and see its result next to it |
| `Seppi --help` | Help |

Add `--vision=off` (or `--no-vision`) to any command to keep the vision tower out of memory for that run;
`Seppi config` → *Vision* stores it permanently. Mode and weights file are separate settings, so picking
`dynamic` (or `on`, `off`, …) never forgets your `mmproj` path.

One-off overrides: `Seppi --port 8004 --drafter dflash2`, `Seppi --vision off` (`auto` / `on` / `off` / a path to an
mmproj file), `Seppi -y` (skip the setup review), `Seppi -q` (don't launch an AI CLI after starting), `Seppi --dry-run` (print the exact command, start nothing).

### Config presets

`Seppi presets` stores named snapshots of the whole launch setup (model, drafter, context, vision, MoE/PLE tuning…)
in `~/.seppi/presets.json`. Each entry shows a one-line summary and its latest bench result; pick one to start the
server with it, apply it, re-bench it, rename it (F2), or delete it. The start menu of a plain `Seppi` run also
offers *Bench current setup…* — the result is saved next to the preset you choose, and the best run ever is kept
as the ⚡ fastest preset automatically.

### Server lifetime vs. the agent

By default the Seppia server **stops automatically when the coding agent exits** (like Copilot closing). Toggle this with
`Seppi config` → "Stop server when the agent exits" (on/off), or turn it off to keep the server warm between sessions.

### Agents

Seppi detects the agents installed on your machine from: `copilot`, `claude` (Claude Code), `codex` (OpenAI), `gemini` (Google), `opencode`, `openclaw`, `cursor-agent`, `qwen`, `amp`, `droid`, `aider`, `goose`, `crush`, `iflow`, `deepseek`. Installed ones are listed bright and selectable; missing ones appear dimmed with "not installed" and are skipped by the arrow keys.

## Interactive picker

Every menu supports:

- **↑ / ↓** — move
- **typing** — filter the list (e.g. type `mtp` to find the MTP drafter)
- **Tab / Enter** — accept
- **Esc** — clear filter (or cancel on text prompts)

## What it configures

The CLI mirrors the [seppia-runner VS Code extension](https://github.com/Sait-t/seppia-runner):

- **Model** — auto-detected from `~/AI/Models` (or folders you configure); each folder containing a `.gguf` or `model.safetensors` is a model
- **Drafter** — `mtp`, `dflash2`, `auto`, `none`, `dspark`, `suffix`, `hybrid` (auto-finds `dflash2` weights next to the model)
- **Context size** — 4K–4M presets or custom, `auto` (Seppi passes `--ctx auto:CAP` so the server fits context to free VRAM up to your cap — no more "KV cache does not fit" rejections)
- **Vision** — mode (`auto`, `on`, `off`, `resident`, `dynamic`) plus an optional `mmproj-*.gguf` weights file (passed as `--vision=…` / `--vision-path=…`)
- **Host** — `127.0.0.1`, `0.0.0.0`, or any LAN/VPN/Tailscale address you add
- **API key** — generated once in `~/.seppi/api.key` and passed via `--api-key-file` (never visible in the process list)
- **Port** — default 8003

Under **Advanced**:

- **KV host parking** (`--kv-host-budget`) — off by default (fast path); `auto` or a size like `8gb` lets the KV cache exceed VRAM over PCIe for very long contexts
- **Elastic KV grow** — on by default (server-side); Seppi can pass `--no-kv-grow` to keep the cache fixed-size
- **Model preset (multi-model)** — generate a `models.ini` from your detected models and serve them all with `--models-preset` (seppia ≥ 0.8.3): one server, live model switching via `GET /v1/models`, no restarts. Pick which models join, which loads on startup; `--max-loaded-models` and `--queue-timeout-s` (default 600s) tune residency and cold-swap patience. Single-model mode remains the fallback when the file is missing or the server is older
- **Spill mode** (`--spill-mode auto|hybrid|gpu`) — how spilled MoE experts execute (seppia ≥ 0.8.3)
- **Draft tuning** (`--draft-tokens`, `--min-confidence`) — speculative-decoding knobs (seppia ≥ 0.8.3)
- **Warmup prefix** — after the server is up, Seppi runs `seppia warmup` once per config change so turn 1 of every agent session restores a parked KV prefix instead of re-prefilling it

New flags are only passed when the installed seppia supports them (version-gated), so older servers (0.8.0–0.8.2) keep working unchanged.

### Updating / installing the seppia binary

`Seppi update` checks the latest [seppia release](https://github.com/sfumato-ai/seppia/releases), detects your CUDA variant from `nvidia-smi` (driver CUDA 13+ → **cu134**, else **cu128**; override with `--cuda cu134|cu128`, `SEPPIA_CUDA`, or the `cudaVariant` config), downloads the matching archive, verifies it against the release's `SHA256SUMS.txt`, and installs it over `%LOCALAPPDATA%\seppia` (`~/.local` on Linux/macOS). It refuses to touch a running server — stop it first (`Seppi stop`). `Seppi update --check` only compares installed vs. latest.

**No seppia installed?** `Seppi update` downloads and installs the newest release for you — the start menu's *Seppia engine* entry and `Seppi status` show the same status and offer the install/update.

The launcher itself updates the same way: the start menu and the server-control menu carry a **Seppi self-update** entry next to *Seppia engine*. It compares the running exe against the newest seppi release, shows the new version when one exists, and on confirm replaces the exe in place (the previous one is kept as `<exe>.old-<version>`; restart seppi afterwards).

If the server refuses to start because the KV cache does not fit VRAM, Seppi offers the largest context that does fit (or a custom size) and restarts automatically. If the server dies mid-generation with `cudaErrorIllegalAddress` (illegal GPU memory access — usually VRAM overcommit), Seppi detects it in the log and offers a restart at half the context, which leaves KV-cache headroom. Either way the smaller context applies to that run only — your saved preference is never overwritten.

Settings live in `~/.seppi/config.json`. The log of the spawned server is `~/.seppi/server.log`.

### VS Code Copilot sync

When VS Code is installed, Seppi keeps the Seppia entry in `chatLanguageModels.json` in sync with the chosen port and context size (`maxInputTokens = ctx − 16384`, `maxOutputTokens = 16384`), so Copilot always talks to the right server.

## Building from source

```powershell
node build-exe.mjs        # bundles seppi.exe from seppi.mjs (needs Node >= 20)
```

Or run the script directly with Node: `node seppi.mjs`.

## Uninstall

Delete `%LOCALAPPDATA%\seppi`, the `~/.seppi` folder (settings + API key), and the PATH/alias entries the installer added.

## License

MIT