# Seppi

Run `Seppi` in PowerShell (or any terminal) to start your local [Seppia](https://github.com/sfumato-ai/seppia) inference server with an interactive setup — model, drafter, context size, host, API key — then pick which AI CLI (Copilot, OpenClaw, DeepSeek, …) to use. Everything you choose is remembered.

```
PS> Seppi

? Ready to start Seppia
❯ Start with current setup   model=Qwen4-35B-A3B-Dflash2  drafter=mtp  ctx=1M  port=8003
  Change settings…
  Exit

Waiting for the server to come up ...ready!

? Which AI CLI should I use?
❯ copilot    GitHub Copilot CLI (default)
  openclaw   OpenClaw CLI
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

## Usage

| Command | What it does |
| --- | --- |
| `Seppi` | Full flow: start the server with the last-used setup, then pick an AI CLI. When the server is already running you get a control menu (launch CLI, restart, stop, logs, settings) |
| `Seppi start` | Start the server only (remembered settings) |
| `Seppi stop` | Stop the running server |
| `Seppi restart` | Stop + start |
| `Seppi status` | Is it running? |
| `Seppi config` | Settings picker: model, drafter, context size, host, port, API key, exit behavior, advanced |
| `Seppi models` | List detected models |
| `Seppi ai` | Launch an AI CLI without touching the server |
| `Seppi key` | Copy / regenerate / set the API key, move the key file |
| `Seppi logs` | Last lines of the server log |
| `Seppi --help` | Help |

One-off overrides: `Seppi --port 8004 --drafter dflash2`, `Seppi -y` (skip the setup review), `Seppi -q` (don't launch an AI CLI after starting), `Seppi --dry-run` (print the exact command, start nothing).

### Server lifetime vs. the AI CLI

By default the Seppia server **stops automatically when the AI CLI exits** (like Copilot closing). Toggle this with
`Seppi config` → "Stop server when the AI CLI closes" (on/off), or turn it off to keep the server warm between sessions.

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
- **Context size** — 4K–4M presets or custom, `auto`
- **Host** — `127.0.0.1`, `0.0.0.0`, or any LAN/VPN/Tailscale address you add
- **API key** — generated once in `~/.seppi/api.key` and passed via `--api-key-file` (never visible in the process list)
- **Port** — default 8003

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