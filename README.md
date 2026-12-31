# localcode

A terminal coding agent for [Ollama](https://ollama.com), llama.cpp and OpenAI-compatible models. Python 3.9+ and the standard library only.

![An illustrative localcode session rendered from the terminal interface, showing the multiline composer and session status](docs/terminal-preview.svg)

*Sample conversation rendered from the interface. Colors and fonts follow your terminal's settings.*

## Install

macOS and Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/EthanWellsSr/localcode/main/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/EthanWellsSr/localcode/main/install.ps1 | iex
```

Then run `localcode` in a project folder. The installer needs only Python 3.9 or newer, and says how to get it if it's missing (on Windows it offers to install it). It asks before installing [Ollama](https://ollama.com) if you don't have it. On first run, localcode offers to start Ollama if it isn't running, then asks which of your installed models to use. If you have none, download one with `ollama pull <model>`; the [Ollama library](https://ollama.com/library) lists them.

localcode uses only Python's standard library, so there's no pip or virtual environment: the installer puts the source in `~/.local/share/localcode` (Windows: `%LOCALAPPDATA%\localcode\src`) and a `localcode` command on your PATH. `localcode --update` updates it, and running the installer again does too. Run `localcode --uninstall` to remove a default installation.

For `/copy` and Ctrl+V on Linux, install `xclip` (X11) or `wl-clipboard` (Wayland). Ubuntu 22.04 and later work; Ubuntu 20.04's Python 3.8 is too old.

### Other ways to install

From a clone, for working on localcode itself:

```bash
git clone https://github.com/EthanWellsSr/localcode.git
cd localcode
pip3 install -e .
```

`-e` keeps the command pointed at the clone, so `git pull` updates it. On Ubuntu 23.04 and later, the system Python refuses `pip3 install` (`error: externally-managed-environment`); use a virtual environment there: `python3 -m venv ~/.venvs/localcode && ~/.venvs/localcode/bin/pip install -e .`, then link `~/.venvs/localcode/bin/localcode` onto your PATH. Or skip installing and run `python3 localcode.py` from the clone.

### Windows

localcode runs on Windows 10 and later, in Windows Terminal or the classic console. Install [Git for Windows](https://git-scm.com/download/win) too: localcode uses its Git Bash for shell commands, so the model's bash commands work as on macOS and Linux. Without Git Bash it falls back to PowerShell and tells the model to use PowerShell syntax; WSL's `bash.exe` is never used, because it runs inside Linux where your project's paths don't match. The installer reminds you if Git is missing (`winget install Git.Git`).

**Auto mode on Windows asks for one-time approval for each model shell command.** Project edits through the file tools and built-in web search and fetch still work in Auto mode without individual approval. See [Auto mode and approvals](#auto-mode-and-approvals).

Commands run in a Windows job object, so a timeout, Ctrl-C or quitting stops everything a command started. Pasting several lines at once is recognized as a paste, not as Enter. `/copy` uses the Windows clipboard.

## Run

```bash
localcode                        # interactive, works in the current directory
localcode -C ~/code/myproject
localcode "fix the failing tests"   # one-shot
localcode -m qwen3-coder:30b        # pick a model
localcode --image screenshot.png "Explain this error"
localcode --plain                 # inline prompts and native terminal scrollback
localcode --version
```

## Tools the model gets

`read_file`, `read_files` (several files in one call), `write_file`, `edit_file`, `apply_files`, `list_dir`, `glob`, `search`, `diff`, `bash`, `web_search`, `web_fetch`.

`read_file` also reads a function, class or method by name: `{"symbol": "Cart.total"}` finds it anywhere in the project, or in one file with `path`. This saves small models from paging through long files to find one definition. When a long file is cut short, the reply lists the file's other definitions with their line numbers.

Use `search` to find text or regex matches in project files. Use `diff` to inspect Git status and tracked changes compared with `HEAD`; it lists untracked files for follow-up with `read_file`.

### Web search and page fetching

Ask localcode to “Search the web for the official Python urllib.parse documentation and cite the source.” The model uses `web_search` to find titles, URLs and snippets, then `web_fetch` to read relevant pages. The existing `search` tool searches project files.

By default, localcode queries [SearXNG](https://docs.searxng.org/dev/search_api.html) at `http://127.0.0.1:8888`. Run it separately with `json` enabled in `search.formats`, or select a provider below. SearXNG forwards searches to its configured engines. Some may block a query while others return results. Localcode never switches providers automatically.

- Set `LOCALCODE_SEARCH_PROVIDER=brave` and `BRAVE_API_KEY` for [Brave Search](https://api-dashboard.search.brave.com/app/documentation/web-search/get-started).
- Set `LOCALCODE_SEARCH_PROVIDER=ollama` and `OLLAMA_API_KEY` for [Ollama web search](https://docs.ollama.com/capabilities/web-search). This sends queries to ollama.com even when inference runs locally.

Run `/status` to see the selected provider. If localcode cannot reach SearXNG, check that the service is running and set `LOCALCODE_SEARXNG_URL` to its base URL without `/search`. A running search service is only needed for `web_search`. You can still fetch a known URL directly.

Search providers receive the query. Keep private information out of searches. Use `--no-auto` to review outgoing queries and URLs. Identical searches reuse results for five minutes in memory, up to 32 entries. `/clear` empties the cache.

`web_fetch` loads an http or https page and gives the model its readable text: scripts, styles and menus are dropped, and only the page's main content is kept when it marks one. Headings, lists, links and code blocks come through as Markdown. JSON and plain text pass through unchanged, and long pages come in parts. When it encounters a Google search URL, a recognized CAPTCHA or an HTTP 403 or 429 response, it suggests using `web_search` to find another source. On macOS it uses the system's root certificates if your Python install doesn't have its own.

### Optional MCP servers

Use [MCPorter](https://github.com/openclaw/mcporter) to connect local stdio servers and remote HTTP servers. The base client needs no extra Python packages. For MCP, install MCPorter separately (tested with 0.20.1 and Node 24) and make `mcporter` available on PATH, or set `LOCALCODE_MCPORTER` to its executable path. On Linux x64 localcode also recognizes an isolated installation of `node-linux-x64` and `mcporter` under `~/.local/share/localcode-mcp/node_modules`.

Open `/mcp` for the picker or use `/mcp help`. For example, with a local server you already trust, replace the paths below with your own.

```text
/mcp add docs -- /absolute/path/to/python /absolute/path/to/server.py
/mcp list
/mcp enable docs
/mcp tools docs
/mcp permissions docs
```

- For HTTP, use `/mcp add docs https://example.org/mcp`. Use `/mcp auth docs` to start browser sign-in for an OAuth server. Tool calls do not launch sign-in.
- To copy a single definition, use `/mcp import opencode /path/to/opencode.json` or `/mcp import codex`. The optional path selects a specific config. The picker also supports Claude Code, Claude Desktop, Cursor, VS Code and Windsurf. Host-specific approval settings and workspace metadata do not transfer.
- Use `/mcp disable docs` to stop future calls or `/mcp remove docs` to forget the definition. Neither uninstalls software or revokes remote credentials.

New and imported servers start disabled. Inspect their commands, arguments, environment and destinations in `~/.config/localcode/mcp.json` (or `$XDG_CONFIG_HOME/localcode/mcp.json`) before enabling. Only enable trusted servers. Even discovery can start a local program with your user permissions or contact a remote system. MCPorter receives only the selected definition, with automatic editor imports disabled. Use environment references for secrets. Imports can copy credentials into the settings file. Avoid pasting secrets into commands.

For example, this server definition keeps a mail server disabled until you review it. Replace the example URL and tool names with those from your server. Restart localcode after editing the file directly.

```json
{
  "servers": {
    "mail": {
      "enabled": false,
      "config": {"baseUrl": "https://example.org/mcp"},
      "readOnly": ["search_mail"],
      "trusted": [],
      "alwaysAsk": ["send_mail", "delete_mail"]
    }
  }
}
```

Use `/status` to check which servers are enabled. If a tool is missing, run `/mcp tools NAME` to refresh the list. Check the server's launch arguments and environment if the tool still doesn't appear. Localcode can only call tools the server advertises.

When servers are enabled the model gets two tools, `mcp_list` and `mcp_call`. Discovery fetches tool descriptions and schemas on demand. For example, ask “Use the docs MCP server to look up URL parsing.” Catalogs are cached for five minutes. Run `/mcp tools docs` to refresh. Each operation runs MCPorter separately, so a local server should tolerate restarts. Text and structured results go to the model. Binary attachments are omitted.

**Permissions** apply to one server and tool at a time. Manual mode asks before discovery and calls. Auto mode allows discovery but asks before calls unless you explicitly trust a tool. Plan mode blocks calls unless you mark the tool read-only. A server's own read-only hint cannot grant access. The **Require approval even in YOLO mode** setting takes precedence over trust and session approvals. Use it for actions such as sending mail or deleting records. Only allow read-only access when you know what a tool does.

### File handling and verification

Long files are returned in pages with the exact `offset` to read next. If the model repeats a read on an unchanged file, localcode returns the requested lines again so the model can use them directly. Asking for more lines, or reading again after a failed edit, returns the text.

localcode includes a compact map of source paths, declarations (with line numbers), and local imports with each request, ranked by the words and identifiers in your request. The map travels with the request rather than in the system prompt, so Ollama's prompt cache stays valid from one request to the next. The model can read related source files together and propose a batch of whole-file edits. Existing files in a batch must still match a full read from the current request. localcode previews the batch before applying it through the usual approvals.

Use repeatable `--check` options to authorize specific project checks after edits. localcode runs those commands without a shell, gives the model one repair attempt on failure, and runs the checks again. In one-shot mode, a remaining verification failure exits with status 1.

```sh
localcode --check './node_modules/.bin/tsc --noEmit' 'Update the announcements screen'
```

Use `--stop-on-pass` with `--check` when the checks cover the whole request. localcode checks after each turn that edits files with its editing tools and finishes as soon as every check passes. A syntax check alone can pass before the requested behavior is complete.

### Auto mode and approvals

Writes, edits, shell commands, web searches and fetches show a diff, command, query or URL and ask before running: `[Y]es / [n]o / [a]lways for this tool`. Enter accepts; `a` remembers that tool for the current session. The status line shows the approval mode; `/status` also lists tools you've allowed for the session.

Auto mode is on by default. On Linux and macOS, model shell commands use a workspace sandbox when available. They can run scripts, builds, pipelines and redirects, and write to the project and a private temporary directory. The sandbox starts with a clean environment and a private home directory, restricts access to host files and network connections, and protects top-level `.git`, `.agents`, `.codex` and `.aws` paths inside the project. A command can still modify or delete ordinary project files.

- **Linux.** LocalCode includes Bubblewrap for x86-64 and ARM64 on glibc 2.38 or newer. It tries the bundled binary first and can fall back to `/usr/bin/bwrap` if already present. Linux must allow the helper to create user namespaces. Some distributions restrict this by executable path.
- **macOS.** LocalCode uses the built-in Seatbelt sandbox through `/usr/bin/sandbox-exec` where available.
- **Windows.** Workspace sandboxing is unavailable. Auto asks for one-time approval before each model shell command, including commands that only read files or run tests. Approved commands run with your normal Windows permissions.

Commands that need host access, such as a Git push, dependency download or write to Git metadata, can request a separate one-time approval to run outside the sandbox. Failed sandbox commands are never automatically rerun. If neither sandbox backend is usable on the current machine, Auto asks before running a model shell command on the host. Auto still allows project edits through the file tools and web access through the dedicated search and fetch tools. Use `--no-auto` or `/auto` to switch to Ask mode.

### ⚠ YOLO MODE

YOLO mode bypasses standard approval prompts. MCP tools explicitly marked to require approval still ask. The model can delete files, read outside the project, run destructive commands, push changes and send sensitive data over the network. Some actions cannot be undone. Plan mode still limits which tools can run.

In an interactive session, type `/yolo` or start with `localcode --yolo`. The warning defaults to **Cancel**. Press Enter on that selection or Esc to keep your current approval settings. Select **Enable YOLO mode** and press Enter to proceed. The red **⚠ YOLO MODE** indicator stays visible while approvals are bypassed. Type `/yolo` again to switch immediately to ask mode, or `/auto` to switch to normal auto mode.

For one-shot commands and piped input, `--yolo` prints a warning to standard error and proceeds without confirmation. Only use it when you trust the project and accept those risks.

### Repair and handoff

`/repair <command>` (for example `/repair pytest`) runs the command, and while it fails, gives the output to the model to find and fix the cause; then it runs the command again. It stops when the command passes, after 5 fix attempts, or when an attempt changes no files. You typed the command, so it runs like a `!` command without asking; the model's edits and commands go through the usual approvals. The command's output doesn't count as your words, so text like "push" in it doesn't let auto mode push. Ctrl-C stops the loop. It isn't available in plan mode.

`/handoff` asks the model to write `handoff.md` for another session, or another model, to continue from: the goal, status, what's done, ordered next steps, decisions and gotchas, how to verify, and open questions. localcode gathers the session's requests, their outcomes, the files they changed and the Git state itself and gives them to the model, so they're included even after the history has been compacted. The model checks the current diff before writing, and the write goes through the usual approvals. When a project has a `handoff.md`, the welcome screen says so; ask the model to continue from it.

Plan mode (`/plan`) is for when you want to hear the model's plan before anything changes. While it's on, the model can read files, search, fetch pages and run read-only commands, and it's told to reply with what it understood and what it would do. Writes, edits, installs, test runs, git changes and other commands are refused, whatever the approval mode. The status line shows when it's on; `/plan` again lets the model make changes. Smaller models don't always follow "confirm before you act" in a message, so use plan mode when it matters.

### Help for small models

Local models make mistakes that hosted ones rarely do. localcode catches the common ones instead of letting a task fail:

- **Edits that almost match.** An `old_string` that differs only in indentation or trailing spaces, or that still carries the `12| ` line prefixes from a read, is matched when exactly one place fits. When nothing matches, the reply shows the closest lines in the file.
- **Patches.** Models trained on unified diffs or `*** Begin Patch` blocks can send them, as an `apply_patch` call or as file content, and localcode applies them.
- **Broken tool calls.** Truncated JSON, JavaScript template literals, unknown tool names (`str_replace`, `cat`, `grep`, …), aliased argument names (`file_path`, `start_line`, …) and calls with no arguments are repaired or answered with an example of the right call. Absolute paths with an invented prefix are mapped into the project.
- **Destructive changes.** Writing a fragment over a whole file is refused once, with the definitions it would delete. An edit that deletes a definition other code still uses gets a warning, and so does a change that leaves a Python, JSON or JavaScript file unparseable.
- **Loops.** Repeating the same call, flipping a file between two versions, or a reply that starts repeating itself is noticed and stopped. Replies are capped at `LOCALCODE_MAX_OUTPUT` tokens.
- **Stopping early.** A model that describes its first step without taking it is asked to go ahead. One that changed source files without running anything is asked once to test its change before it finishes.
- **The environment.** The system prompt names the project's likely test command and says when only `python3` exists.
- **GPU fit.** localcode warns when a model is running partly on the CPU, which is several times slower.

## Output

localcode runs full-window on the terminal's alternate screen, like `vim` or `htop`: your earlier terminal output is out of view while it runs and comes back unchanged when you quit. A compact header shows the workspace, leaving room for the conversation. The input stays pinned at the bottom, above the model, approval mode, context usage, and last reply's speed. A context meter appears in wider windows; narrow windows use a percentage.

The welcome screen shows the version and tells you whether project instructions were loaded. Try `/status` for the full session details, including your model server address. It doesn't call the model or consume context.

Scroll back through the conversation with the mouse wheel, PgUp/PgDn or Shift+↑/↓, including while the model is thinking or streaming and while an approval prompt waits, so you can read a long diff before answering. Output is kept while you scroll; scroll down or press PgDn to return to the newest output. Other keys typed while the model is working are ignored, so wait for the prompt before typing your next message. Because the mouse wheel is handled by localcode, selecting text with the mouse needs your terminal's override key held while dragging (Fn in Terminal.app, Option in iTerm2). Use `--plain` if you prefer native terminal scrolling, selection, or a simpler display. `NO_COLOR=1` also uses inline prompts without color. Piped output stays plain Markdown.

Reasoning models' thinking is collapsed to a single "✻ Thought for Ns" line (set `LOCALCODE_SHOW_THINKING=1` to see it).

An example of the layout (colors omitted):

```text
  ◆ localcode v0.6.5  /  Ollama
  ~/code/myproject

Your project. Your models.  localcode v0.6.5
Start with a task, or explore before making changes.

/model choose a model   /help keys and commands
────────────────────────────────────────────────────────────────────────────────
❯ Ask about this project…  / commands
────────────────────────────────────────────────────────────────────────────────
  gemma4:26b-a4b-it-qat · ask before changes · ▱▱▱▱▱▱▱▱ 0% context
  / commands · Ctrl-R history · Shift-Enter newline
```

Replies are rendered as Markdown while they stream: headings and **bold** in bold, `code` in color, bullets as •, code blocks with a side bar, and tables drawn as aligned boxes that fit the terminal width. When output is piped instead of shown in a terminal, the raw Markdown is passed through.

## Clipboard and images

In the full-screen editor, **Ctrl+V** inserts clipboard text at the cursor. Multiline text stays editable until you press Enter. Pasting text keeps any images already attached to your draft. Use `/image` when you only want to attach an image. If your terminal handles the shortcut itself or you use `--plain`, use the terminal’s paste command (often Ctrl+Shift+V on Linux or Command+V on macOS).

Attach files or paste clipboard images with a vision model on Ollama or an OpenAI-compatible server on Linux, Windows or macOS.

Copy a screenshot or one local PNG, JPEG or WebP file from Windows Explorer, macOS Finder or a Linux file manager. Press **Ctrl+V** (Control+V on Mac) in the full-screen editor. When you see `Attached images: 1`, you can copy and paste another file or type your question and press Enter. If the terminal intercepts Ctrl+V or you use `--plain`, enter `/image` on its own.

- **Linux** uses `wl-paste` or `xclip` for copied files. On Ubuntu, use `sudo apt install wl-clipboard` for Wayland or `sudo apt install xclip` for X11. GNOME's `gjs` with GTK 3 can also read image pixels.
- **Windows** uses Windows PowerShell in STA mode.
- **macOS** reads the system pasteboard through `osascript`.

Enter `/image screenshot.png` to attach a file. Repeat to attach more, or use `/image clear` to remove pending images. PNG, JPEG and WebP paths are relative to the project directory (`-C`). For a single task, run `localcode --image before.png --image after.png "What changed?"`.

If the server doesn't report vision support, localcode rejects the image prompt before sending it. In interactive mode it keeps the prompt and images. Switch with `/model`, then enter `/retry`. Switching models drops previously sent images from context.

## Commands and keys

Type `/` and a menu of commands appears under the input: ↑/↓ to choose, Tab to complete, Enter to run, Esc to close. Search by name or description: `/clipboard` finds `/copy`. The menu scrolls as you move through its results. After `/model ` it searches your installed models.

The model picker is searchable too: type part of a name, parameter size, or `native tools` / `text fallback`. ↑/↓ moves through results, PgUp/PgDn moves a page, Enter chooses, and Esc cancels. It keeps the current model selected when first opened and adapts to your window size.

| Command | |
| --- | --- |
| `/model` | Open the model picker, then the thinking level when the model has one, then the context window; `/model <name> [level]` switches straight to one |
| `/mcp` | Manage MCP servers, tool discovery, imports, authentication and per-tool approvals |
| `/models` | Refresh the model picker or use `/models help` for Hugging Face commands |
| `/providers` | List, add or remove endpoints (see below) |
| `/gpu` | List loaded models and NVIDIA memory usage when available |
| `/load [name]` | Preload the current or named model on a managed server |
| `/unload` | Release the selected managed model until the next prompt |
| `/status` | Show the model, server address, workspace, instructions, context, and approvals |
| `/history` | Search saved prompts; in full-screen mode, the selected prompt returns to editing without being sent |
| `/image <path>` | Attach an image for the next prompt. Use `/image clear` to remove pending images or `/image` alone to paste |
| `/retry` | Resend a rejected image prompt after switching models |
| `/copy` | Copy the last assistant reply to the clipboard (`pbcopy` on macOS, the system clipboard on Windows) |
| `/export [path]` | Save a Markdown conversation; defaults to a timestamped file in the workspace and refuses to overwrite files |
| `/clear` | Start a fresh conversation (re-reads `AGENTS.md`) |
| `/init` | Have the model look around the project and write an `AGENTS.md` with its commands, layout and conventions |
| `/handoff [path]` | Have the model write `handoff.md` (or `path`) so another session can pick up the work |
| `/repair <command>` | Run a command; while it fails, the model fixes the project and localcode runs it again (up to 5 attempts) |
| `/plan` | Toggle plan mode: the model can only read and search, and replies with a plan |
| `/auto` | Toggle Auto mode. On Windows, Auto asks before each model shell command. |
| `/yolo` | ⚠ YOLO MODE bypasses standard approvals. Confirm to enable, repeat to disable |
| `/help` | Show commands and keys |
| `/exit` | Quit |

Enter `!<command>` to run a shell command in the project directory. The command, output, and exit status appear in the chat and are included in the model's context. Output is capped at 24,000 characters and commands stop after 60 seconds.

| Key | |
| --- | --- |
| Mouse wheel, PgUp/PgDn, Shift+↑/↓ | Scroll back through the conversation |
| ↑/↓ | Step through past entries (saved across sessions in `~/.config/localcode/history.jsonl`) |
| Ctrl-V | Paste text at the cursor or attach an image in full-screen mode |
| Ctrl-R | Search prompt history and return a selection to the editor without sending it |
| Shift+Enter | Insert a newline; Enter sends. Long lines wrap below automatically; the composer grows to five rows, then scrolls vertically |
| ↑/↓ in a multiline draft | Move between lines; Ctrl-A / Ctrl-E moves to the start/end of the current line |
| `\` then Enter | Start a new line; pasting multi-line text also works |
| Ctrl-C | Clear the line; on an empty line, quit |
| Ctrl-D | Quit on an empty line; otherwise delete the next character |
| Ctrl-A / Ctrl-E, Ctrl-U / Ctrl-K, Ctrl-W | Start/end of line, delete to start/end, delete word |

The model you pick is remembered for next time (in `~/.config/localcode/state.json`); switching keeps the conversation text and drops previously sent images.

## Keep useful work

Shift+Enter uses the terminal’s [extended keyboard protocol](https://sw.kovidgoyal.net/kitty/keyboard-protocol/). If your terminal sends the same code for Enter and Shift+Enter, configure Shift+Enter to send `\x1b[13;2u` (hex `1b 5b 31 33 3b 32 75`) or LF (`0a`). Backslash followed by Enter also inserts a newline.

Use Ctrl-R to find a previous prompt by a few words. Select it, revise it in the composer, then press Enter when ready. Cancelling keeps your current draft. In `--plain` mode, `/history` offers numbered selection and prints the chosen prompt for copying; readline also provides your shell's usual history search.

After a useful reply, `/copy` puts its original Markdown on the Mac clipboard, including code fences. On Linux it tries `wl-copy`, `xclip`, or `xsel` if installed; on Windows it uses the system clipboard. If the terminal has no clipboard access, it points you to `/export`.

Use `/export notes.md` to keep the conversation in your project, or `/export` for a timestamped filename. Export includes user messages and assistant replies without internal instructions, tool-call payloads, or file contents returned by tools. It creates a new file and never overwrites one. These commands do not make model requests or change the current context.

## Settings

| Env var | Default |
| --- | --- |
| `LOCALCODE_MODEL` | the last model you picked, optionally qualified as `provider::model` |
| `LOCALCODE_NUM_CTX` | the size picked in `/model` for that model, else `131072` (128k, or the model's maximum if smaller); setting it overrides the picker |
| `OLLAMA_HOST` | `http://localhost:11434` |
| `LOCALCODE_NUM_GPU` | Ollama's choice; `999` puts every layer of the model on the GPU (see Model notes) |
| `LOCALCODE_SHOW_THINKING` | off; `1` prints reasoning models' thinking in full |
| `LOCALCODE_MAX_OUTPUT` | `12288` tokens per reply, thinking included |
| `LOCALCODE_VERIFY_NUDGE` | on; `0` stops asking the model to test its changes before finishing |
| `LOCALCODE_API` | `ollama`; `openai` talks to an OpenAI-style server instead (see below) |
| `LOCALCODE_BASE_URL` | `http://localhost:8080/v1`: where the OpenAI-style server's API starts, `/v1` included |
| `LOCALCODE_SEARCH_PROVIDER` | `searxng`, also supports `brave` and `ollama` independently of your model server |
| `LOCALCODE_SEARXNG_URL` | `http://127.0.0.1:8888` (base URL without `/search`) |
| `LOCALCODE_MCPORTER` | optional path to the MCPorter executable |
| `LOCALCODE_API_KEY` | none; sent as a bearer token to the OpenAI-style server |

`/model` asks for the context window after the model (and thinking level): 32k, 64k, 128k, or the model's own maximum, never more than the model supports. It defaults to 128k and is saved per model.

When the next request would pass 85% of the context window, the model writes a summary of the conversation so far (what you asked, what it changed, what it learned about the code, what's left) and the summary replaces the earlier messages; your current request and its two most recent tool steps stay word for word. This happens once each time the window fills, with a one-line notice, and the work carries on. Sizes come from Ollama's own token counts. If the current work alone is still too big, localcode stops and asks for a narrower request. `/export` and `/handoff` still see the whole conversation. There is no limit on the number of steps in a task; localcode stops a model that keeps repeating the same tool call, and Ctrl-C stops a task at any time.

### Switching providers

With no provider file, localcode uses Ollama by default. To combine servers, create `~/.config/localcode/providers.json` (under `XDG_CONFIG_HOME` when set). For example, on a dedicated local GPU:

```json
{
  "ollama": {"kind":"ollama","url":"http://127.0.0.1:11434","managed":true},
  "llama": {"kind":"llama","url":"http://127.0.0.1:8080/v1","managed":true}
}
```

Run `localcode` without `LOCALCODE_API`. Explicitly setting that variable pins one backend for legacy scripts. Choose with `/model` or run `localcode -m llama::my-model`. Short names work when unique. Switching keeps conversation text, removes previously sent images, and uses the selected endpoint for subsequent prompts. Only add endpoints you trust with that history. Use `/clear` before changing trust boundaries.

Use `/providers add NAME KIND URL [managed]` and `/providers remove NAME`. Restart after creating the first provider list. Include every endpoint you want listed. For example, add a generic server with `/providers add studio openai http://localhost:1234/v1`. For a bearer token add `"key_env":"MY_SERVER_KEY"` to that endpoint and set the named environment variable. The shared picker skips offline endpoints.

Management defaults to off. Opt in only for local Ollama and llama.cpp routers on loopback. Switching between managed models releases the previous selection and preloads the new one. A server can also evict models according to its own memory policy. Avoid management for shared servers. LocalCode checks router slots before unloading, but Ollama cannot tell which client owns a model. If loading fails, the previous selection remains and may need to reload. Cold starts can take minutes.

Run a recent llama.cpp build with one preset per GGUF model, for example:

```sh
llama-server --host 127.0.0.1 --port 8080 --models-preset models.ini --models-max 1 --models-autoload
```

```ini
version = 1
[my-model]
model = /absolute/path/to/model.gguf
ctx-size = 8192
parallel = 1
```

Start the servers separately. Edit the preset file for model-specific offload, cache and sampling options. Restart the router after editing presets, then refresh with `/models`. For a single-model llama.cpp server use kind `openai` without management.

### Hugging Face model manager

Use a managed local llama.cpp router with preset reloading enabled. LocalCode expects the router's existing preset file at `~/.config/llama.cpp/localcode.ini`. If you used the example above, set `LOCALCODE_MODELS_PRESET` to the absolute path of `models.ini` before starting LocalCode. Set `LOCALCODE_MODELS_DIR` to change the download folder from `~/models/huggingface`.

| Command | What it does |
| --- | --- |
| `/models search glm` | Search public GGUF repositories and choose a file by quantization and total size. |
| `/models download OWNER/REPO NAME` | Go straight to the file picker. Omit NAME to derive a name from the filename. |
| `/models list` | List presets installed by the manager. |
| `/model NAME` | Switch to a model. Bare `/models` still refreshes the full picker. |
| `/models settings NAME` | Change context, KV cache, GPU layers and Flash Attention for an unloaded managed model. |
| `/models benchmark NAME` | Run three short trials or test increasing inputs up to 128K, limited by the slot size. |
| `/models remove NAME` | Confirm deletion of an unloaded managed preset and its GGUF files. |

Choose a trusted publisher. LocalCode asks before downloading, verifies every shard against the repository's SHA-256 metadata and refreshes the router. Repeat the same download to resume an interruption. The context defaults to 131,072 tokens, capped at the detected model limit. Weight size excludes cache and runtime memory. Switch away before editing or removing a model. Handwritten presets remain under manual control.

Benchmarks use synthetic tokens and 128 output tokens per trial. They measure prompt processing and generation separately. A benchmark can unload the previous model and leave the target loaded without changing the chat selection. On shared servers, schedule it when other clients are idle.

### Other model servers

localcode can also use a server that speaks the OpenAI-style chat API, such as [Strata](https://github.com/Niko1221/Strata), llama.cpp's `llama-server`, LM Studio or vLLM. Start the server with the model loaded, then:

```sh
LOCALCODE_API=openai LOCALCODE_BASE_URL=http://localhost:8080/v1 localcode
```

For images, the selected model in `/models` must list `image` in `architecture.input_modalities` or `input_modalities`, or advertise `vision` in its capabilities when input modalities are absent.

The server sets the context size and GPU use when it starts, so `/model` doesn't ask for a context size: localcode uses the size the server reports, else `LOCALCODE_NUM_CTX`, else 32k. Set `LOCALCODE_NUM_CTX` to the size the server runs at, so compaction happens before the server's limit. `/model` lists the models the server offers, without sizes, and offers no thinking levels. Downloading models is left to the server.

On startup, localcode looks for `AGENTS.md` (any capitalization) in the project and quietly adds it to the system prompt. A line under the banner says whether it was found and ingested.

## Model notes

### Thinking levels

When the model you pick in `/model` can think, a second picker sets how much. localcode asks Ollama for the model's own list: Ollama 0.34.3 and later report each model's thinking values and default in `/api/show`, so the choices always match what the model accepts. Examples:

| Model family | Choices | Ollama's default |
|---|---|---|
| gpt-oss | low, medium, high effort (can't turn thinking off) | medium |
| Qwen 3.8 | off, low, medium, extra-high effort | medium |
| Glimmer | off, low, medium, high, max effort | high |
| Gemma 4, GLM 4.7, MiMo, Cohere, LFM 3, Laguna, Nemotron 3 Nano, Qwen 3.5 and the thinking variants of Qwen 3, Qwen 3 VL, DeepSeek 3.1 and Cogito | on, off | on |
| Nemotron 3.5 Nano and Super | on, off, medium | on |
| Models that always think (OLMo 3 Think) or never do | none: the second picker is skipped | |

On an older Ollama, gpt-oss gets low, medium and high, other thinking models get on and off. The picker marks Ollama's default. The level is saved per model, shown in the status line and `/status`, and can be set directly with `/model gpt-oss:20b high` or, for one run, `--think low`. `--direct-tools` turns thinking off whatever the level.

`--direct-tools` is an opt-in mode for models that describe tool calls in prose or get stuck before sending one. It uses minimal reasoning and zero temperature. After reading source files, the model's next reply must be a JSON tool call or final answer. The flag applies to the launch, so you can use it for one model without changing your usual session.

```sh
localcode -m <model> --direct-tools
```

Some models print tool calls as text instead of returning them as structured calls (qwen2.5-coder writes bare JSON; qwen3-coder writes `<function=...>` XML). localcode parses both formats.

`/model` includes installed Ollama models when Ollama is configured. Download more with `ollama pull <model>`.

On Linux with an NVIDIA card, Ollama's quantized context cache halves the memory the context takes, at a small cost in
accuracy that varies by model. To turn it on, run
`sudo systemctl edit ollama`, add these lines under `[Service]`, then `sudo systemctl restart ollama`:

```ini
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
```

## Development

No runtime dependencies are needed.

Run the unit tests with `python3 -m unittest discover -s tests -t .`. GitHub Actions runs them on Linux, macOS and Windows with Python 3.9 and 3.13, and runs the installer smoke checks in `.github/workflows`.
