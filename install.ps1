# Install localcode on Windows (PowerShell):
#   irm https://raw.githubusercontent.com/EthanWellsSr/localcode/main/install.ps1 | iex
#
# localcode is standard-library Python, so no pip or virtual environment is involved: the source goes in
# %LOCALAPPDATA%\localcode\src (a git clone when git is available, so `localcode --update` is a git pull),
# and a localcode command goes in %LOCALAPPDATA%\localcode\bin, which is added to your user PATH. Running it
# again updates the install.
#
# Settings (environment variables): LOCALCODE_HOME (install folder), LOCALCODE_REF (branch or tag, default
# main), LOCALCODE_INSTALL_OLLAMA / LOCALCODE_INSTALL_PYTHON = yes|no (skip the questions).

# Everything runs in its own scope: irm | iex runs in your session, which must keep its own settings.
& {
# Native commands are checked through $LASTEXITCODE; "Stop" would turn git's stderr into errors on PowerShell 5.1.
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$Repo = if ($env:LOCALCODE_REPO) { $env:LOCALCODE_REPO } else { "EthanWellsSr/localcode" }
$Ref = if ($env:LOCALCODE_REF) { $env:LOCALCODE_REF } else { "main" }
$Root = if ($env:LOCALCODE_HOME) { $env:LOCALCODE_HOME } else { Join-Path $env:LOCALAPPDATA "localcode" }
$Src = Join-Path $Root "src"
$Bin = Join-Path $Root "bin"

function Ask($Question, $Setting) {
    if ($Setting -eq "yes") { return $true }
    if ($Setting -eq "no") { return $false }
    if (-not [Environment]::UserInteractive -or [Console]::IsInputRedirected) { return $false }
    $answer = Read-Host "$Question [Y/n]"
    return ($answer -eq "" -or $answer -match "^(y|yes)$")
}

function Find-Python {
    # The py launcher first; then python, skipping the Microsoft Store stub that only opens the Store.
    $tries = @(@("py", "-3"), @("python"), @("python3"))
    foreach ($try in $tries) {
        $exe = $try[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        $pyArgs = @($try | Select-Object -Skip 1) + @("-c", "import sys; print(sys.executable) if sys.version_info >= (3, 9) else sys.exit(1)")
        try {
            $path = & $exe @pyArgs 2>$null
            if ($LASTEXITCODE -eq 0 -and $path -and (Test-Path $path)) { return ($path | Select-Object -First 1).Trim() }
        } catch { }
    }
    return $null
}

# ---- Python 3.9 or newer
$Python = Find-Python
if (-not $Python) {
    if ((Get-Command winget -ErrorAction SilentlyContinue) -and
        (Ask "localcode needs Python 3.9 or newer, which isn't installed. Install Python 3.12 now?" $env:LOCALCODE_INSTALL_PYTHON)) {
        winget install --id Python.Python.3.12 -e --scope user --accept-package-agreements --accept-source-agreements
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
        $Python = Find-Python
    }
    if (-not $Python) {
        throw "localcode needs Python 3.9 or newer. Install it with: winget install Python.Python.3.12 (or from python.org), then run this again."
    }
}
Write-Host "Using $(& $Python -c "import sys; print('Python', sys.version.split()[0])") at $Python"

# ---- the source: a git clone when possible, else the archive
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$git = Get-Command git -ErrorAction SilentlyContinue
if ((Test-Path (Join-Path $Src ".git")) -and $git) {
    Write-Host "Updating $Src"
    git -C $Src fetch --quiet origin $Ref
    if ($LASTEXITCODE -ne 0) { throw "couldn't fetch $Ref from https://github.com/$Repo" }
    git -C $Src checkout --quiet $Ref 2>$null
    if ($LASTEXITCODE -ne 0) { git -C $Src checkout --quiet FETCH_HEAD }
    git -C $Src merge --quiet --ff-only FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { throw "couldn't update $Src without losing local changes there; commit or discard them first" }
} elseif ($git -and -not $env:LOCALCODE_NO_GIT) {
    Write-Host "Downloading localcode into $Src"
    if (Test-Path $Src) { Remove-Item -Recurse -Force $Src }
    git clone --quiet --depth 1 --branch $Ref "https://github.com/$Repo.git" $Src 2>$null
    if ($LASTEXITCODE -ne 0) {
        git clone --quiet "https://github.com/$Repo.git" $Src
        if ($LASTEXITCODE -ne 0) { throw "couldn't clone https://github.com/$Repo" }
        git -C $Src checkout --quiet $Ref
        if ($LASTEXITCODE -ne 0) { throw "no branch or tag $Ref in https://github.com/$Repo" }
    }
} else {
    Write-Host "Downloading localcode into $Src (no git: archive)"
    $zip = Join-Path $env:TEMP "localcode-$([guid]::NewGuid()).zip"
    $unpacked = Join-Path $env:TEMP "localcode-$([guid]::NewGuid())"
    Invoke-WebRequest "https://codeload.github.com/$Repo/zip/$Ref" -OutFile $zip -UseBasicParsing
    Expand-Archive $zip -DestinationPath $unpacked
    if (Test-Path $Src) { Remove-Item -Recurse -Force $Src }
    Move-Item (Get-ChildItem $unpacked | Select-Object -First 1).FullName $Src
    Remove-Item -Force $zip; Remove-Item -Recurse -Force $unpacked
}
if (-not (Test-Path (Join-Path $Src "localcode.py"))) { throw "the download has no localcode.py; check LOCALCODE_REF=$Ref" }

# ---- the localcode command
New-Item -ItemType Directory -Force -Path $Bin | Out-Null
function Portable($Path) {
    # cmd reads the launcher in the console's code page; %LOCALAPPDATA% keeps a non-ASCII user name out of it.
    foreach ($name in "LOCALAPPDATA", "USERPROFILE") {
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($value -and $Path.StartsWith($value, [StringComparison]::OrdinalIgnoreCase)) {
            return "%$name%" + $Path.Substring($value.Length)
        }
    }
    return $Path
}
$launcher = "@echo off`r`nrem localcode launcher, written by install.ps1. Run the installer again to update it.`r`n" +
            "`"$(Portable $Python)`" `"$(Portable (Join-Path $Src 'localcode.py'))`" %*`r`n"
[IO.File]::WriteAllText((Join-Path $Bin "localcode.cmd"), $launcher, [Text.Encoding]::ASCII)
Write-Host "Installed $(& (Join-Path $Bin 'localcode.cmd') --version) as $Bin\localcode.cmd"

# ---- PATH
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $userPath) { $userPath = "" }
$onPath = ($userPath -split ";") -contains $Bin
if (-not $onPath) {
    [Environment]::SetEnvironmentVariable("Path", (($userPath.TrimEnd(";"), $Bin) -join ";").TrimStart(";"), "User")
    Write-Host "Added $Bin to your PATH."
}
if (-not (($env:Path -split ";") -contains $Bin)) { $env:Path = "$env:Path;$Bin" }

# ---- Git Bash, which localcode uses for shell commands
if (-not $git) {
    Write-Host "Tip: install Git for Windows (winget install Git.Git) so the model's shell commands run in Git Bash; without it localcode uses PowerShell."
}

# ---- Ollama
if ((Get-Command ollama -ErrorAction SilentlyContinue) -or (Test-Path (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"))) {
    Write-Host "Ollama is installed."
} elseif ((Get-Command winget -ErrorAction SilentlyContinue) -and
          (Ask "localcode runs models with Ollama, which isn't installed. Install Ollama now?" $env:LOCALCODE_INSTALL_OLLAMA)) {
    winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
} else {
    Write-Host "Install Ollama from https://ollama.com/download before running localcode."
}

Write-Host ""
Write-Host "Done. Start localcode in a project folder:  cd your-project; localcode"
Write-Host "If you have no models yet, download one with: ollama pull <model>. Update later with: localcode --update"
if (-not $onPath) { Write-Host "Open a new terminal if the localcode command isn't found in this one." }
}
