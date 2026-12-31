# Changelog

Each version is a git tag. `localcode --version`, the header and `/status` show the version you're running.

## v1.17.0 — 2026-12-31

- Bundle Bubblewrap for Linux x86-64 and ARM64. Auto uses the bundled binary when the host supports it.
- Sandbox Auto mode shell commands on macOS with Seatbelt. Host access still requires one-time approval. Windows retains per-command approval.

## v1.16.0 — 2026-12-31

- Run Auto mode shell commands in a Bubblewrap workspace sandbox on Linux, with private temporary storage and isolated network access.
- Request one-time approval for commands that need host access. Auto asks before running shell commands on systems without Bubblewrap.

## v1.15.0 — 2026-12-31

- Search Hugging Face and download public GGUF quantizations with resumable transfers and SHA-256 verification.
- Register downloads with a managed llama.cpp router and configure context, KV cache, GPU offload, and Flash Attention per model.
- Measure prompt processing and generation speeds with synthetic benchmarks.

## v1.14.0 — 2026-12-30

- Browse Ollama, llama.cpp routers and OpenAI-compatible endpoints together. Switch providers in a session with `/model` and keep thinking and context preferences per provider and model.
- Manage endpoints with `/providers`, refresh with `/models`, and inspect memory with `/gpu`. Opt in to `/load`, `/unload` and automatic release of the previous selection on managed local servers.
- Respect the llama.cpp router preset context when the model advertises a larger training limit.

## v1.13.0 — 2026-12-30

- Connect local and remote MCP servers through optional MCPorter. Use `/mcp` to add or import disabled servers, review tools, sign in and manage permissions. Models discover schemas on demand.

## v1.12.0 — 2026-12-30

- Confirm before enabling ⚠ YOLO MODE interactively. The status line warns when tool approvals are bypassed. One-shot and piped `--yolo` runs warn on stderr without waiting for input.

## v1.11.1 — 2026-12-29

- Ctrl+V in the full-screen editor now pastes editable text on Linux, Windows and macOS, including multiline code. Screenshots and copied image files still attach as images.

## v1.11.0 — 2026-12-29

- Find sources with `web_search` using local SearXNG or optional Brave and Ollama search APIs. Search results include URLs and are cached in memory for five minutes. `web_fetch` flags common access challenges and directs the model to other sources.

## v1.10.0 — 2026-12-29

- Attach one local PNG, JPEG or WebP file copied from Windows Explorer or macOS Finder with Ctrl+V or `/image`.

## v1.9.0 — 2026-12-29

- Attach an image copied from a Linux file manager with Ctrl+V or `/image`. Use `wl-clipboard` on Wayland or `xclip` on X11.
- Send attached images to OpenAI-compatible servers that report image input support for the selected model, including llama.cpp.

## v1.8.0 — 2026-12-29

- Paste clipboard images on Windows and macOS with Ctrl+V in the full-screen editor or `/image` at either prompt.

## v1.7.0 — 2026-12-29

- Attach PNG, JPEG or WebP files to Ollama prompts with `/image <path>` or repeatable `--image` on Linux, macOS and Windows. On Linux, Ctrl+V in the full-screen editor or `/image` alone attaches a clipboard image.
- When Ollama doesn't report vision support, localcode holds the prompt and attachments. Switch with `/model` and use `/retry`, or discard attachments with `/image clear`. Switching models removes previously sent images from context.

- Compaction is now done by the model: when the next request would pass 85% of the context window, the model summarizes the conversation so far and the summary replaces it, keeping the current request and its two most recent tool steps word for word. It happens once each time the window fills, not on every step, so Ollama's prompt cache stays valid. Sizes come from Ollama's token counts instead of a fixed 3 bytes per token, which compacted at about a third of the window. The old mechanical compaction (recaps and shortened tool results) is gone.
- No step limit: a task no longer stops after 40 steps. Repeated tool calls are still caught, and Ctrl-C stops a task.
- `/model` asks for the context window after the model: 32k, 64k, 128k or the model's maximum, saved per model. The default is now 128k (`LOCALCODE_NUM_CTX` still overrides it).
- The status line's context use and speed update live while the model replies, and after compaction.
- Compaction turns the model's thinking off (or to its lowest effort) for the summary, and retries once with twice the room if the summary comes back empty, instead of ending the task.
- Ollama's XML tool-call parser errors ("XML syntax error ... unexpected EOF", seen with Qwen 3.5) are asked for again instead of ending the task.
- `/model` lists every model installed in Ollama, without recommendations. There is no built-in default model: until you pick one, localcode asks, and one-shot runs need `-m` or `LOCALCODE_MODEL`. With no models installed, it says how to download one.
- `read_file` reads a function, class or method by name (`symbol`), in one file or anywhere in the project. The repository map lists definitions with line numbers, ranks files by the request, and travels with the request so Ollama's prompt cache stays valid.
- Edits that differ only in indentation, trailing spaces, copied line-number prefixes or separator spaces are matched; a miss shows the closest lines. Unified diffs and `*** Begin Patch` blocks are applied.
- Malformed tool calls (truncated JSON, template literals, unknown tool or argument names, no arguments) are repaired or answered with an example. Invented absolute paths are mapped into the project.
- Writing a fragment over a whole file is refused once; deleting a definition still in use, or leaving a Python, JSON or JavaScript file unparseable, gets a warning. `apply_files` shows every file it needs read in one error.
- Loops are caught: flip-flopping a file between two versions, replies that repeat themselves, and duplicate calls in one message. Replies are capped at `LOCALCODE_MAX_OUTPUT` tokens.
- A model that announces a step without taking it is asked to go ahead; one that changed source files without running anything is asked to test first (`LOCALCODE_VERIFY_NUDGE=0` turns this off).
- The system prompt names the project's likely test command and says when only `python3` exists.
- Warn when a model runs partly on the CPU; show Ollama's error message, with a hint when a model doesn't fit in memory.
- Add `/init` to write an `AGENTS.md` for a project, and show a `!` prompt in shell mode.
- `LOCALCODE_NUM_GPU=999` puts every layer on the GPU, and localcode suggests it when a model is just short of fitting. The README explains Ollama's quantized context cache.
- Malformed tool calls that Ollama rejects are asked for again or repaired instead of ending the task: Gemma 4's own parser errors, and words written before a call's arguments.
- A reply that is raw tool-call markup Ollama didn't parse is asked for again instead of being taken as the answer.
- `write_file` and `apply_files` take off `read_file` line numbers copied into whole-file content.
- Add unit tests and GitHub Actions on Linux, macOS and Windows.
- The tool implementations moved from `localcode.py` into their own module, `tools.py`. No behavior change; the agent, REPL and model clients stayed where they were.

## v1.6.0 — 2026-11-30

- Install with one line: `curl -fsSL https://raw.githubusercontent.com/EthanWellsSr/localcode/main/install.sh | sh` on macOS and Linux, `irm https://raw.githubusercontent.com/EthanWellsSr/localcode/main/install.ps1 | iex` on Windows. No pip or virtual environment; the installer asks before installing Ollama.
- `localcode --update` updates an install.
- On first run, localcode offers to start Ollama when it isn't running and to download `gpt-oss:20b` when no model is installed.
- Document installing on Ubuntu.

## v1.5.0 — 2026-11-30

- Run on Windows 10 and later, full-screen and plain: shell commands use Git Bash (never WSL), or PowerShell without it; commands run in a job object so timeouts, Ctrl-C and quitting stop everything they started; console keys, the mouse wheel, pastes and resizes work; `/copy` uses the Windows clipboard.
- Read and write project files, git output, state and history as UTF-8 on every platform.
- Choosing Yes with the arrow keys in the full-screen approval menu no longer denies the command.
- Auto mode treats `C:/` paths as absolute.

## v1.4.0 — 2026-11-30

- `/model` offers each model's own thinking levels as Ollama reports them (Ollama 0.34.3 and later): for example off to extra-high for Qwen 3.8, off to max for Glimmer, on/off/medium for Nemotron 3.5, and on/off for Gemma 4, GLM and DeepSeek 3.1. The picker marks Ollama's default; models with one fixed setting skip it.

## v1.3.0 — 2026-11-30

- Add `/handoff [path]`: the model writes `handoff.md` with the goal, status, what's done, next steps, decisions, how to verify and open questions, so another session or model can continue the work. The welcome screen mentions a project's `handoff.md`.

## v1.2.0 — 2026-11-30

- `/model` offers the picked model's thinking levels, asked live from Ollama: low, medium and high effort for gpt-oss, on and off for other thinking models, or the model's default. The level is saved per model; set it directly with `/model <name> <level>` or for one run with `--think`.

## v1.1.0 — 2026-11-30

- Add `/repair <command>`: run a command and, while it fails, let the model fix the project and run it again, up to 5 attempts.
- Compact long conversations before sending them to Ollama: earlier requests become a short recap and older tool output is shortened, with no extra model calls. A request still too large stops with a message naming the limit.
- Stop a model that repeats the same tool call, and fail one-shot runs that hit the step limit or get two empty replies.
- Keep the start and the end of long command output; shell output sent to the model is capped at 10,000 characters.
- Tell the model when its tool-call arguments aren't valid JSON instead of running the tool without them.
- Run commands with no stdin, in bash, in their own process group: timeouts and Ctrl-C stop the whole group, and a command that leaves background jobs running returns when it exits.
- Keep CRLF line endings and non-UTF-8 bytes when editing files; refuse an empty `old_string` in `edit_file`.
- Answer every tool call when Ctrl-C interrupts a tool.
- Auto mode: ask about `sed`, values attached to short options (`sort -o/tmp/x`), `tree -o`, `date -s` and `tail -f` combinations, and ask before reading, listing or searching outside the project.
- `diff` works before the first commit, and `glob` matches files directly under `**/`.

## v1.0.0 — 2026-11-28

- Move the commit watermark out of the subject line into an `Assisted-by: localcode (<model>)` trailer.
- Leave chained or piped `git commit` commands untouched instead of breaking their operators.

## v0.9.0 — 2026-11-06

- Add `search` for project text search and `diff` for Git status and tracked changes.
- Guide models to use the available search and diff tools directly.

## v0.8.0 — 2026-11-06

- Move terminal rendering, output helpers and the searchable picker into `localcode_ui.py`.
- Repeated reads of unchanged files return the requested lines again, instead of telling the model to reuse an earlier response.

## v0.7.1 — 2026-11-05

- Auto mode is now enabled by default. Use `--no-auto` to start with approval required for all writes, commands, and web fetches.

## v0.7.0 — 2026-11-05

- Enter `!<command>` to run a shell command in the project directory. Its output and exit status appear in the chat and are sent to the model as context.

## v0.6.7 — 2026-11-02

- The cursor is hidden while the model works, instead of sitting at the end of the output. It shows at an approval prompt while you answer, and in the input box once the model is done.
- The hint under the input box no longer mentions PgUp (the mouse wheel and PgUp still scroll).

## v0.6.6 — 2026-11-02

- Fix a crash when the window is resized while localcode is writing to a slow terminal: the redraw now waits until the write finishes instead of failing with "reentrant call". This was also why CI failed now and then.
- The terminal tests keep reading localcode's output until it exits, and print every thread's stack if it hangs.

## v0.6.5 — 2026-11-02

- The welcome screen no longer shows suggested prompts.

## v0.6.4 — 2026-11-02

- Plan mode (`/plan`): the model can read, search, fetch and run read-only commands, and replies with its plan. Anything that changes files or state is refused until you turn plan mode off.
- The system prompt asks the model to share its understanding first when you ask for that, and on large or unclear tasks, and to follow instructions about how to work even at the end of a long message.
- Reasoning models get their own reasoning back between the tool calls of a task, which keeps gpt-oss from thinking out loud in its replies. Reasoning from finished tasks is still dropped.

## v0.6.3 — 2026-11-02

- Auto mode approves `git add` and `git commit -m …`, and a plain `git push` when your latest message asks to push. Force-pushes, deleting branches, pushing tags, amending and skipping hooks still ask.

## v0.6.2 — 2026-11-02

- After a failed `edit_file`, reading that file again returns its text instead of "you already read this", so the model can copy the exact text and retry.
- The repeat-read guard only refuses a read that asks for no more than an earlier one; asking for more lines (a bigger `limit`) is answered.
- A reply that is only a tool's arguments with no tool name runs that tool when exactly one tool fits. Otherwise localcode asks the model once to retry, instead of ending the turn silently.
- The spinner clears the rest of its line, so switching from "waiting for model" to "thinking" leaves no leftover text.

## v0.6.1 — 2026-11-02

- Approval prompts keep the mouse wheel and PgUp/PgDn inside localcode, so you can scroll back through a long diff before answering. Previously the terminal scrolled its own history instead and the prompt went out of view.

## v0.6.0 — 2026-11-02

- `web_fetch` tool: the model can read web pages (docs, API references, JSON endpoints) as readable text, in parts for long pages.
- Auto mode (`--auto`, `/auto`): approves edits inside the project, web fetches, read-only commands, git queries and test runs; still asks about anything risky.
- The version is shown in the header, the welcome screen and `/status`.

## v0.5.0 — 2026-11-02

- Scroll the conversation while the model is thinking or streaming; output is kept while you're scrolled back.
- Approval prompts reliably take over keyboard input during a run.

## v0.4.0 — 2026-11-02

- Multiline composing, searchable command and model choosers, `/history`, `/copy` and `/export` (PR #1).

## v0.3.0 — 2026-10-31

- Terminal polish, session guidance and more reliable input.
- Terminal regression tests portable across macOS and Python 3.9.

## v0.2.0 — 2026-10-30

- Full-window interface: pinned banner and input box, alternate screen, scrollable conversation, `/` command menu.
- Markdown rendering while replies stream, `/model` picker, saved input history, collapsed thinking.
- Batch file reads with paging, `AGENTS.md` instructions, `pip install -e .`.

## v0.1.0 — 2026-10-30

- First version: a coding agent for local Ollama models with file, search and shell tools.
