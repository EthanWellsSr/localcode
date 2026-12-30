"""Optional named model endpoints. Only explicitly managed local backends release models."""
import json
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    kind: str
    url: str
    managed: bool = False
    key_env: str = ""

    def __post_init__(self):
        if self.kind not in ("ollama", "llama", "openai") or not isinstance(self.url, str):
            raise ValueError("Expected ollama, llama or openai and a server URL")
        url = urllib.parse.urlsplit(self.url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.query or url.fragment or not isinstance(self.key_env, str)):
            raise ValueError("Use an HTTP(S) base URL without credentials, query or fragment")
        if self.kind == "llama" and not self.url.endswith("/v1"):
            raise ValueError("llama router URL must end in /v1")
        if type(self.managed) is not bool or self.managed and (
                self.kind == "openai" or url.hostname not in ("localhost", "127.0.0.1", "::1")):
            raise ValueError("Only local Ollama and llama.cpp routers can be managed")

    def request(self, path, body=None, timeout=5):
        base = self.url[:-3] if self.kind == "llama" else self.url
        headers = {"Content-Type": "application/json"}
        if self.key_env and os.getenv(self.key_env):
            headers["Authorization"] = "Bearer " + os.environ[self.key_env]
        req = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None,
                                     headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)

    def models(self):
        if self.kind == "ollama":
            return {m["name"]: m for m in self.request("/api/tags")["models"]}
        return {m["id"]: m for m in self.request("/v1/models" if self.kind == "llama" else "/models")["data"]}

    def loaded(self):
        if self.kind == "ollama":
            return {m["name"] for m in self.request("/api/ps", timeout=15)["models"]}
        return {k for k, m in self.models().items() if m.get("status", {}).get("value") == "loaded"}

    def change(self, model, load, context=0):
        if not self.managed:
            raise ValueError("Model management is disabled for this provider")
        if self.kind == "ollama":
            payload = {"model": model, "stream": False}
            if load:
                payload["options"] = {"num_ctx": context}
            else:
                payload["keep_alive"] = 0
            result = self.request("/api/generate", payload, 300)
            if result.get("error"):
                raise ValueError(result["error"])
        else:
            if not load:
                slots = self.request("/slots?" + urllib.parse.urlencode({"model": model}))
                if not slots or any(s.get("is_processing", True) for s in slots):
                    raise ValueError("Router has busy slots. Try again when idle.")
            self.request("/models/load" if load else "/models/unload", {"model": model}, 30)
        deadline = time.monotonic() + 300
        while True:
            if self.kind == "llama":
                status = self.models().get(model, {}).get("status", {}).get("value")
                if status == ("loaded" if load else "unloaded"):
                    return
                if status in (None, "failed", "error") or load and status == "unloaded":
                    raise ValueError("Router could not transition the model. Check its log.")
            elif (model in self.loaded()) == load:
                return
            if time.monotonic() > deadline:
                raise ValueError("Model transition timed out. Check /gpu and the server log.")
            time.sleep(.5)


def read_providers(path):
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a provider map")
    providers = {}
    for name, spec in data.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not isinstance(spec, dict):
            raise ValueError("Invalid provider name or configuration")
        try:
            providers[name] = Provider(**spec)
        except TypeError as error:
            raise ValueError(f"Check provider fields for {name}") from error
    return providers


def catalog(providers):
    models, errors = {}, {}
    for name, provider in providers.items():
        try:
            for model, info in provider.models().items():
                if isinstance(model, str) and model.isprintable() and model:
                    models[name + "::" + model] = info
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors[name] = str(error)
    return models, errors


def resolve(model, names):
    if model in names:
        return model
    matches = [key for key in names if key.partition("::")[2] == model]
    return matches[0] if len(matches) == 1 else None


def prepare(providers, target, previous, context, preload):
    """Release only the previous selection. Never sweep other applications' models."""
    name, _, model = target.partition("::")
    provider = providers[name]
    if not provider.managed:
        if preload:
            raise ValueError("Use /model to select an unmanaged endpoint")
        return
    old, _, last = (previous or "").partition("::")
    if old in providers and previous != target and providers[old].managed and last in providers[old].loaded():
        providers[old].change(last, False)
    if preload and model not in provider.loaded():
        provider.change(model, True, context)
