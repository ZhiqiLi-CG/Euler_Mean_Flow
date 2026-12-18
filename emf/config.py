import os
import re

import yaml

_ENV = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand(value):
    """Expand ${VAR} / ${VAR:-default} in strings."""
    if isinstance(value, str):
        def repl(m):
            v = os.environ.get(m.group(1), m.group(2))
            if v is None:
                raise KeyError(f"environment variable {m.group(1)} is not set (needed by the config)")
            return v
        return _ENV.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def _set(cfg, dotted, raw):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(raw)


def load_config(path, overrides=()):
    """Load a YAML config; `overrides` are strings like `train.total_steps=1000`."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides:
        k, v = ov.split("=", 1)
        _set(cfg, k, v)
    return _expand(cfg)
