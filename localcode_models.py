"""Hugging Face GGUF downloads and llama.cpp router library management."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import urllib.parse
import urllib.request

from tools import web_context

HUB = "https://huggingface.co"
REPO = r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*"
ALIAS = r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}"
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


def metadata(path):
    with urllib.request.urlopen(HUB + "/api/models" + path, context=web_context(), timeout=30) as response:
        return json.load(response)


def search(query):
    params = urllib.parse.urlencode(dict(search=query, filter="gguf", sort="downloads", limit=30))
    return [m["id"] for m in metadata("?" + params) if re.fullmatch(REPO, m["id"])]


def variants(repo):
    """Group complete sets of shards. Only use version-pinned files with SHA-256 metadata."""
    if not re.fullmatch(REPO, repo):
        raise ValueError("Use a Hugging Face owner/repository name")
    doc = metadata("/" + repo + "?blobs=true")
    rev = doc["sha"]
    if not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError("Invalid repository revision")
    files = {}
    for item in doc["siblings"]:
        name = item["rfilename"]
        digest = (item.get("lfs") or {}).get("sha256", "")
        if (not re.fullmatch(r"[a-zA-Z0-9_.+/-]+\.gguf", name, re.I)
                or any(part in ("", ".", "..") for part in name.split("/"))
                or "mmproj" in name.lower() or not re.fullmatch("[a-f0-9]{64}", digest)
                or not isinstance(item.get("size"), int) or item["size"] <= 0):
            continue
        files[name] = (HUB + "/" + repo + "/resolve/" + rev + "/" + urllib.parse.quote(name),
                       item["size"], digest)
    choices = {}
    for name in files:
        match = SHARD.search(name)
        if not match:
            choices[name] = [files[name]]
        elif match[1] == "00001" and 1 < int(match[2]) <= len(files):
            parts = [name[:match.start()] + f"-{i:05}-of-{match[2]}.gguf"
                     for i in range(1, int(match[2]) + 1)]
            if all(p in files for p in parts):
                choices[name] = [files[p] for p in parts]
    return dict(sorted(choices.items(), key=lambda pair: total(pair[1])))


def total(files):
    return sum(size for _, size, _ in files)


def download(files, folder, report=print):
    """Resume by content hash, validating every byte before promoting a file."""
    folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Refusing a linked model directory")
    paths = []
    for url, size, digest in files:
        dest = folder / urllib.parse.unquote(url.rsplit("/", 1)[1])
        part = folder / (digest + ".part")
        if part.is_symlink() or dest.is_symlink() or dest.parent != folder:
            raise ValueError("Unsafe model path")
        paths.append(dest)
        source = dest if dest.exists() else part
        pos = source.stat().st_size if source.exists() else 0
        if pos > size or dest.exists() and pos != size:
            raise ValueError(f"Unexpected existing file size for {source}")
        if shutil.disk_usage(folder).free < size - pos:
            raise ValueError("Not enough disk space for " + dest.name)
        sha = hashlib.sha256()
        if pos:
            with source.open("rb") as f:
                for chunk in iter(lambda: f.read(4 << 20), b""):
                    sha.update(chunk)
        if pos < size:
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, context=web_context(), timeout=120) as response:
                if pos and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {pos}-")):
                    raise ValueError("Server did not honor resume for " + str(part))
                step = max(size // 10, 1)
                with part.open("ab") as f:
                    for chunk in iter(lambda: response.read(4 << 20), b""):
                        if pos + len(chunk) > size:
                            raise ValueError("Download exceeds advertised size")
                        f.write(chunk)
                        sha.update(chunk)
                        pos += len(chunk)
                        if pos // step != (pos - len(chunk)) // step:
                            report(f"{dest.name}  {pos * 100 // size}%")
        if pos != size:
            raise ValueError("Incomplete download. Repeat the command to resume.")
        if sha.hexdigest() != digest:
            if source == part:
                part.unlink()
            raise ValueError("SHA-256 mismatch for " + dest.name)
        if source == part:
            os.link(part, dest)
            part.unlink()
        report("Verified " + dest.name)
    return paths


def dimensions(path):
    """Read bounded numeric GGUF metadata without loading weights or vocabulary strings."""
    values = {}
    lengths = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    with path.open("rb") as f:
        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def skip(kind, count):
            if kind == 8:
                if count > 2000000:
                    raise ValueError("Invalid GGUF string count")
                for _ in range(count):
                    f.seek(number("Q"), 1)
            elif kind < len(lengths) and lengths[kind]:
                f.seek(lengths[kind] * count, 1)
            else:
                raise ValueError("Unsupported GGUF metadata type")

        try:
            if f.read(4) != b"GGUF" or number("I") not in (2, 3):
                raise ValueError("Expected GGUF v2 or v3 weights")
            number("Q")
            for _ in range(min(number("Q"), 65536)):
                size = number("Q")
                if size > 65536:
                    raise ValueError("Invalid GGUF key")
                key = f.read(size)
                kind = number("I")
                if key.startswith(b"tokenizer."):
                    break
                field = key.partition(b".")[2].decode("ascii", errors="replace")
                if kind == 4:
                    values[field] = number("I")
                elif kind == 9:
                    item, count = number("I"), number("Q")
                    if field == "attention.head_count_kv" and item in (4, 5) and count <= 4096:
                        values[field] = [number("I") for _ in range(count)]
                    else:
                        skip(item, count)
                else:
                    skip(kind, 1)
        except (struct.error, OverflowError) as error:
            raise ValueError("Invalid GGUF header") from error
    return values


def context_limit(path):
    return dimensions(path).get("context_length")


def estimate(paths, context, cache):
    """Approximate full-attention weights + KV, excluding runtime and compute buffers."""
    meta = dimensions(paths[0])
    n = min(context, meta.get("context_length") or context)
    weights = sum(p.stat().st_size for p in paths)
    summary = f"{weights/1024**3:.2f} GiB weights"
    heads = meta.get("attention.head_count_kv")
    if not heads or not meta.get("block_count"):
        return summary + " · cache size architecture-dependent"
    count = sum(heads) if isinstance(heads, list) else heads * meta["block_count"]
    dim = meta.get("embedding_length", 0) // max(1, meta.get("attention.head_count", 1))
    width = meta.get("attention.key_length", dim) + meta.get("attention.value_length", dim)
    if "attention.kv_lora_rank" in meta:
        return summary + " · compressed attention cache depends on llama.cpp"
    if not width:
        return summary
    kv = n * count * width * {"q8_0": 34/32, "q4_0": 18/32, "f16": 2}[cache]
    return f"{summary} + ~{kv/1024**3:.2f} GiB full KV at {n:,} tokens, plus runtime buffers"


def profile(context=131072, cache="q8_0", flash="on", layers="auto"):
    if not 512 <= context <= 2097152 or cache not in ("q8_0", "q4_0", "f16"):
        raise ValueError("Invalid context or cache type")
    if flash not in ("on", "auto") or layers not in ("auto", "999", "0"):
        raise ValueError("Invalid flash attention or GPU offload choice")
    options = {"ctx-size": context, "cache-type-k": cache, "cache-type-v": cache,
               "flash-attn": flash, "batch-size": 512, "ubatch-size": 128, "fit-target": 512,
               "parallel": 1, "jinja": "true", "threads": min(os.cpu_count() or 4, 16)}
    if layers != "auto":
        options["n-gpu-layers"] = layers
    return options


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            if path.exists():
                shutil.copymode(path, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class Library:
    """Keep existing hand-written presets intact. Own only explicitly marked sections."""
    def __init__(self, router, root=None, ini=None):
        if not router.managed or router.kind != "llama":
            raise ValueError("Choose a managed local llama.cpp router in /providers")
        self.router = router
        self.root = Path(root or os.getenv("LOCALCODE_MODELS_DIR") or "~/models/huggingface").expanduser().resolve()
        self.ini = Path(ini or os.getenv("LOCALCODE_MODELS_PRESET") or
                        "~/.config/llama.cpp/localcode.ini").expanduser().resolve()

    def folder(self, name):
        if not re.fullmatch(ALIAS, name) or (self.root / name).is_symlink():
            raise ValueError("Invalid model name or linked directory")
        return self.root / name

    def read(self):
        if not self.ini.is_file():
            raise ValueError(f"Set LOCALCODE_MODELS_PRESET to the router's existing INI file ({self.ini})")
        return self.ini.read_bytes()

    def managed(self):
        return re.findall(r"(?m)^\[([A-Za-z0-9_.-]+)\]\r?\n; localcode-hf ", self.read().decode())

    def block(self, name, files, options):
        folder = self.folder(name)
        if not files or any(p.parent != folder or not re.fullmatch(r"[\w.+-]+\.gguf", p.name, re.I)
                            or p.is_symlink() for p in files):
            raise ValueError("Invalid library file")
        if any(c in str(folder) for c in "\r\n;#"):
            raise ValueError("Invalid preset path")
        return (f"[{name}]\n; localcode-hf " + json.dumps([p.name for p in files]) +
                f"\nmodel = {files[0]}\n" + "".join(f"{k} = {v}\n" for k, v in options.items()))

    def existing(self, name, data):
        folder = self.folder(name)
        match = re.search(r"(?m)^\[" + re.escape(name) + r"\]\r?\n; localcode-hf (.+)$", data.decode())
        if not match:
            raise ValueError("Only manager-installed presets can be edited or removed")
        files = [folder / s for s in json.loads(match[1])]
        end = data.decode().find("\n[", match.end())
        section = data.decode()[match.start():None if end < 0 else end + 1]
        keys = dict(re.findall(r"(?m)^([a-z-]+) = (.+)$", section))
        options = profile(int(keys.get("ctx-size", "0")), keys.get("cache-type-k"),
                          keys.get("flash-attn"), keys.get("n-gpu-layers", "auto"))
        options["threads"] = int(keys.get("threads", "0"))
        original = self.block(name, files, options)
        if not section.startswith(original) or section[len(original):].strip():
            raise ValueError("Preset edited outside LocalCode. Review it manually.")
        return original.encode(), files

    def update(self, name, old, new, remove=False):
        if old != self.read():
            raise ValueError("Preset file changed during operation. Retry.")
        atomic_write(self.ini, new)
        try:
            models = self.router.request("/v1/models?reload=1", timeout=30)["data"]
            if any(m["id"] == name for m in models) == remove:
                raise ValueError("Router did not apply the preset. Check LOCALCODE_MODELS_PRESET.")
        except (Exception, KeyboardInterrupt):
            if self.read() == new:
                atomic_write(self.ini, old)
                try:
                    self.router.request("/v1/models?reload=1", timeout=30)
                except (OSError, ValueError):
                    pass
            raise

    def register(self, name, paths, options):
        data = self.read()
        if name in self.router.models() or re.search(r"(?m)^\[" + re.escape(name) + r"\]", data.decode()):
            raise ValueError("Model name already exists")
        limit = context_limit(paths[0])
        options = dict(options)
        if limit:
            options["ctx-size"] = min(options["ctx-size"], limit)
        self.update(name, data, data + b"\n" + self.block(name, paths, options).encode())
        return options["ctx-size"]

    def edit(self, name, options=None):
        data = self.read()
        old, files = self.existing(name, data)
        if self.router.models().get(name, {}).get("status", {}).get("value") != "unloaded":
            raise ValueError("Unload the model before editing or removing it")
        if options is None:
            if any(str(path).encode() in data.replace(old, b"", 1) for path in files):
                raise ValueError("Another preset references these weights")
            self.update(name, data, data.replace(old, b"", 1), remove=True)
            for path in files:
                path.unlink(missing_ok=True)
        else:
            limit = context_limit(files[0])
            if limit and options["ctx-size"] > limit:
                raise ValueError(f"Model maximum is {limit} tokens")
            self.update(name, data, data.replace(old, self.block(name, files, options).encode(), 1))


def benchmark(router, name, sizes, report=print):
    """Measure uncached prefill and decoding using synthetic token IDs, never chat history."""
    if not router.managed or router.kind != "llama":
        raise ValueError("Choose a managed llama.cpp router")
    states = {key: model.get("status", {}).get("value") for key, model in router.models().items()}
    if name not in states:
        raise ValueError("Choose a model from your managed llama.cpp router")
    if any(state in ("loading", "unloading") for state in states.values()):
        raise ValueError("Router changing models. Retry when idle.")
    loaded = router.loaded()
    if name not in loaded:
        if len(loaded) > 1:
            raise ValueError("Multiple models loaded. Load the benchmark target first.")
        for previous in loaded:
            router.change(previous, False)
        router.change(name, True)
    slots = router.request("/slots?" + urllib.parse.urlencode({"model": name}))
    if not slots or any(s.get("is_processing", True) for s in slots):
        raise ValueError("Model busy. Try again when idle.")
    limit = min(s["n_ctx"] for s in slots)
    tokens = router.request("/tokenize", {"model": name, "content": "def double(x): return 2*x\n" * 64},
                            timeout=30)["tokens"]
    if not tokens:
        raise ValueError("Tokenizer returned no tokens")
    results = []
    sizes = list(sizes)
    if len(set(sizes)) > 1:
        sizes = list(dict.fromkeys(min(n, limit - 256) for n in sizes))
    for size in sizes:
        n = min(size, limit - 256)
        if n <= 0:
            raise ValueError("Not enough context for benchmark")
        report(f"{name} · measuring {n:,} input tokens")
        prompt = (tokens * (n // len(tokens) + 1))[:n]
        response = router.request("/completion", {"model": name, "prompt": prompt, "n_predict": 128,
                                  "temperature": 0, "seed": 2, "cache_prompt": False, "ignore_eos": True},
                                  timeout=1800)
        t = response.get("timings", {})
        if not all(isinstance(t.get(k), (int, float)) for k in
                   ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second")):
            raise ValueError("Router returned no benchmark timings")
        results.append(t)
        report(f"{t['prompt_n']:,} input · {t['prompt_per_second']:.1f} prompt tok/s · "
               f"{t['predicted_n']} output · {t['predicted_per_second']:.1f} generated tok/s")
    if len(results) > 1 and len(set(sizes)) == 1:
        average = sum(t["predicted_per_second"] for t in results) / len(results)
        report(f"Average generation · {average:.1f} tok/s")
    return results


ACTIONS = {
    "search": "search public Hugging Face GGUF repositories",
    "download": "choose a quantization from OWNER/REPO",
    "list": "show managed downloads",
    "settings": "edit context, cache and GPU settings",
    "benchmark": "measure uncached prompt and generation speed",
    "remove": "unregister and delete a managed download",
    "help": "show model manager commands",
}

HELP = """Hugging Face · public GGUF models
/models search QUERY               search, select a quantization and install
/models download OWNER/REPO [NAME] pick a file and register it under an optional alias
/models list                       list manager-installed presets
/models settings [NAME]            edit an unloaded managed preset
/models benchmark [NAME]           time a router model using synthetic prompts
/models remove [NAME]              unregister and delete a managed download
/model                             select an installed model"""


def manage(command, providers, choose, current="", report=print):
    action, _, arg = command.strip().partition(" ")
    arg = arg.strip()
    if action not in ("search", "download", "settings", "benchmark", "remove", "list"):
        report(HELP)
        return
    if action in ("search", "download") and not arg:
        report(HELP)
        return

    def select(items, title, start=0):
        if not items:
            raise ValueError("No matches. Check the name or try another repository.")
        i = choose(items, start=start, title=title)
        return None if i is None else items[i]

    def confirm(title, verb):
        return choose(["Cancel", verb], title=title, confirm=True) == 1

    routers = {k: v for k, v in providers.items() if v.managed and v.kind == "llama"}
    if not routers:
        raise ValueError("Set up a managed local llama.cpp router in /providers first.")
    key = next(iter(routers)) if len(routers) == 1 else select(sorted(routers), "Choose a router")
    if not key:
        return
    lib = Library(routers[key])
    router = lib.router
    if action == "list":
        report("\n".join(lib.managed()) or "No Hugging Face downloads managed here yet.")
        return
    if action == "benchmark":
        name = arg.removeprefix(key + "::") or select(sorted(router.models()), "Benchmark which model?")
        if not name:
            return
        size = select(["Quick · 1K repeated three times", "Extended · 1K, 8K, 32K, up to 128K"],
                      "Uncached input · 128 output tokens per run")
        if size and confirm(f"Load {name} and run synthetic prompts? Other models may unload.", "Benchmark"):
            sizes = [1005] * 3 if size.startswith("Quick") else [1005, 8115, 32685, 128715]
            benchmark(router, name, sizes, report)
        return
    if action in ("settings", "remove"):
        name = arg or select(lib.managed(), "Choose a manager-installed preset")
        if not name:
            return
        if current == key + "::" + name:
            raise ValueError("Switch to another model first with /model.")
        old, paths = lib.existing(name, lib.read())
        if action == "remove":
            if confirm(f"Delete {len(paths)} GGUF file(s) and preset {name} from {lib.folder(name)}?", "Delete"):
                lib.edit(name)
                report("Removed " + name)
            return
        report(old.decode().strip())
    else:
        if action == "search":
            repo = select(search(arg), "Hugging Face · public GGUF repositories")
            if not repo:
                return
            name = ""
        else:
            repo, _, name = arg.partition(" ")
        choices = variants(repo)
        rows = {f"{total(parts) / 1e9:6.2f} GB  {filename}": parts for filename, parts in choices.items()}
        selected = select(list(rows), repo + " · select weights by total download size")
        if not selected:
            return
        files = rows[selected]
        filename = urllib.parse.unquote(files[0][0].rsplit("/", 1)[1])
        name = name or re.sub(r"[^a-z0-9_.-]", "-", SHARD.sub(".gguf", filename).lower()[:-5])[:96]
        lib.read()
        folder = lib.folder(name)
        if name in router.models() or name in lib.managed():
            raise ValueError("Name in use. Use /models download OWNER/REPO NEW-NAME")
        report(f"{repo} · {name} · {total(files)/1024**3:.2f} GiB weights on disk. Cache and compute need extra memory.")
    defaults = {}
    contexts = [8192, 16384, 32768, 65536, 131072, 196608, 262144, 524288]
    if action == "settings":
        defaults = dict(re.findall(r"(?m)^([a-z-]+) = (.+)$", old.decode()))
        limit = context_limit(paths[0])
        if limit:
            contexts = [n for n in contexts if n < limit] + [limit]
    contexts = sorted(set(contexts + [int(defaults.get("ctx-size", 131072))]))

    def setting(key, choices, title, default=0):
        start = choices.index(defaults[key]) if key in defaults else default
        return select(choices, title, start)

    ctx = setting("ctx-size", list(map(str, contexts)), "Context tokens · capped at the GGUF limit on install", 4)
    if not ctx:
        return
    cache = setting("cache-type-k", ["q8_0", "q4_0", "f16"], "Key and value cache")
    if not cache:
        return
    gpu = setting("n-gpu-layers", ["auto", "999", "0"], "GPU layers · auto fit, 999 for maximum, 0 for CPU")
    if not gpu:
        return
    flash = setting("flash-attn", ["on", "auto"], "Flash attention")
    if not flash:
        return
    options = profile(int(ctx), cache, flash, gpu)
    if action == "settings":
        if confirm(f"{estimate(paths, int(ctx), cache)}\nApply settings for {name} and refresh router?", "Apply"):
            lib.edit(name, options)
            report("Updated " + name)
        return
    title = (f"Install {repo} · {selected.strip()} as {name}?\n"
             f"{ctx} tokens · {cache} cache · GPU {gpu} · flash {flash}\nOnly use trusted publishers.")
    if confirm(title, "Download"):
        paths = download(files, folder, report)
        report(estimate(paths, int(ctx), cache))
        actual = lib.register(name, paths, options)
        report(f"Registered {key}::{name} · {actual:,} context · /model {key}::{name}")
