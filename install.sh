#!/bin/sh
# Install localcode on macOS or Linux:
#   curl -fsSL https://raw.githubusercontent.com/EthanWellsSr/localcode/main/install.sh | sh
#
# localcode is standard-library Python, so no pip or virtual environment is involved: the source goes in
# ~/.local/share/localcode (a git clone when git is available, so `localcode --update` is a git pull), and a
# small launcher goes in ~/.local/bin. Running it again updates the install.
#
# Settings (environment variables): LOCALCODE_HOME (install folder), LOCALCODE_BIN (launcher folder),
# LOCALCODE_REF (branch or tag, default main), LOCALCODE_INSTALL_OLLAMA=yes|no (skip the question).
set -eu

REPO="${LOCALCODE_REPO:-EthanWellsSr/localcode}"
REF="${LOCALCODE_REF:-main}"
HOME_DIR="${LOCALCODE_HOME:-$HOME/.local/share/localcode}"
BIN_DIR="${LOCALCODE_BIN:-$HOME/.local/bin}"

say() { printf '%s\n' "$*"; }
fail() { printf 'localcode install: %s\n' "$*" >&2; exit 1; }

ask() {  # ask "question" -> 0 for yes; reads the terminal, since stdin is this script under curl | sh
    [ -r /dev/tty ] && [ -w /dev/tty ] || return 1
    printf '%s [Y/n] ' "$1" > /dev/tty
    read -r answer < /dev/tty || return 1
    case "$answer" in ""|y|Y|yes|Yes) return 0 ;; *) return 1 ;; esac
}

# ---- Python 3.9 or newer
PYTHON=""
for candidate in python3 python3.14 python3.13 python3.12 python3.11 python3.10 python3.9 python; do
    path=$(command -v "$candidate" 2>/dev/null) || continue
    # On a Mac without the command line tools, /usr/bin/python3 is a stub that opens an installer dialog.
    if [ "$(uname)" = Darwin ] && [ "$path" = /usr/bin/python3 ] && ! xcode-select -p >/dev/null 2>&1; then
        continue
    fi
    if "$path" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
        PYTHON=$("$path" -c 'import sys; print(sys.executable)')
        break
    fi
done
if [ -z "$PYTHON" ]; then
    if [ "$(uname)" = Darwin ]; then
        fail "localcode needs Python 3.9 or newer. Install it with \`xcode-select --install\` or \`brew install python\`, then run this again."
    elif command -v apt-get >/dev/null 2>&1; then
        fail "localcode needs Python 3.9 or newer. Install it with \`sudo apt install python3\`, then run this again."
    else
        fail "localcode needs Python 3.9 or newer. Install it with your package manager, then run this again."
    fi
fi
say "Using $("$PYTHON" -c 'import sys; print("Python", sys.version.split()[0])') at $PYTHON"

# ---- the source: a git clone when possible, else the release archive
mkdir -p "$(dirname "$HOME_DIR")"
if [ -d "$HOME_DIR/.git" ] && command -v git >/dev/null 2>&1; then
    say "Updating $HOME_DIR"
    git -C "$HOME_DIR" fetch --quiet origin "$REF"
    git -C "$HOME_DIR" checkout --quiet "$REF" 2>/dev/null || git -C "$HOME_DIR" checkout --quiet FETCH_HEAD
    # Fast-forward only, so local changes in the install are never overwritten.
    git -C "$HOME_DIR" merge --quiet --ff-only FETCH_HEAD \
        || fail "couldn't update $HOME_DIR without losing local changes there; commit or discard them first"
elif command -v git >/dev/null 2>&1 && [ -z "${LOCALCODE_NO_GIT:-}" ]; then
    say "Downloading localcode into $HOME_DIR"
    rm -rf "$HOME_DIR"
    git clone --quiet --depth 1 --branch "$REF" "https://github.com/$REPO.git" "$HOME_DIR" 2>/dev/null \
        || { git clone --quiet "https://github.com/$REPO.git" "$HOME_DIR" && git -C "$HOME_DIR" checkout --quiet "$REF"; }
else
    say "Downloading localcode into $HOME_DIR (no git: archive)"
    tmp=$(mktemp -d)
    curl -fsSL "https://codeload.github.com/$REPO/tar.gz/$REF" | tar -xz -C "$tmp"
    rm -rf "$HOME_DIR"
    mv "$tmp"/* "$HOME_DIR"
    rmdir "$tmp"
fi
[ -f "$HOME_DIR/localcode.py" ] || fail "the download has no localcode.py; check LOCALCODE_REF=$REF"

# ---- the launcher
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/localcode" <<EOF
#!/bin/sh
# localcode launcher, written by install.sh. Run the installer again to update it.
exec "$PYTHON" "$HOME_DIR/localcode.py" "\$@"
EOF
chmod +x "$BIN_DIR/localcode"
say "Installed $("$BIN_DIR/localcode" --version) as $BIN_DIR/localcode"

# ---- PATH
case ":$PATH:" in
    *":$BIN_DIR:"*) on_path=yes ;;
    *) on_path=no ;;
esac
if [ "$on_path" = no ]; then
    case "${SHELL:-}" in
        */zsh) rc="$HOME/.zshrc" ;;
        */bash) if [ "$(uname)" = Darwin ]; then rc="$HOME/.bash_profile"; else rc="$HOME/.bashrc"; fi ;;
        */fish) rc="" ;;
        *) rc="$HOME/.profile" ;;
    esac
    if [ -n "$rc" ]; then
        if ! grep -qs "$BIN_DIR" "$rc"; then
            printf '\n# Added by the localcode installer\nexport PATH="%s:$PATH"\n' "$BIN_DIR" >> "$rc"
            say "Added $BIN_DIR to your PATH in $rc"
        fi
        path_note="Open a new terminal (or run: export PATH=\"$BIN_DIR:\$PATH\") so the localcode command is found."
    else
        path_note="Add $BIN_DIR to your PATH: fish_add_path $BIN_DIR"
    fi
fi

# ---- Ollama
if command -v ollama >/dev/null 2>&1 || [ -d /Applications/Ollama.app ]; then
    say "Ollama is installed."
else
    install_ollama=no
    case "${LOCALCODE_INSTALL_OLLAMA:-ask}" in
        yes) install_ollama=yes ;;
        no) ;;
        *) if ask "localcode runs models with Ollama, which isn't installed. Install Ollama now?"; then install_ollama=yes; fi ;;
    esac
    if [ "$install_ollama" = yes ]; then
        if [ "$(uname)" = Darwin ]; then
            if command -v brew >/dev/null 2>&1; then
                brew install ollama && brew services start ollama
            else
                say "Download the Ollama app from https://ollama.com/download and open it once."
            fi
        else
            curl -fsSL https://ollama.com/install.sh | sh
        fi
    else
        say "Install Ollama from https://ollama.com/download before running localcode."
    fi
fi

say ""
say "Done. Start localcode in a project folder:  cd your-project && localcode"
say "If you have no models yet, download one with: ollama pull <model>. Update later with: localcode --update"
if [ "${on_path:-yes}" = no ]; then
    say "$path_note"
fi
