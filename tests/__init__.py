"""localcode's settings come from LOCALCODE_* variables read when it's imported. Tests are run from shells that
set them, including by localcode's own model, whose commands inherit its settings (an OpenAI-style server, a
trace file), so the tests drop them and always start from the defaults."""
import os
import tempfile

# Never let a test contact or unload models in the user's provider library.
_config = tempfile.TemporaryDirectory()
os.environ["XDG_CONFIG_HOME"] = _config.name

for name in [n for n in os.environ if n.startswith("LOCALCODE_")]:
    del os.environ[name]
