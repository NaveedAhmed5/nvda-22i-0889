"""Model registry: versioned joblib artifacts, a manifest, a ``current`` pointer and
sha256-verified loading with fallback to the previous valid version.

Layout (``models_dir``):
    nvda-v1.joblib, nvda-v2.joblib, ...   retained artifacts (never deleted)
    manifest.json                          {"versions": {version: entry}} in creation order
    current.json                           {"version": ..., "sha256": ...}
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from nvda.data.hashing import sha256_file
from nvda.policy import SERVING

PREFIX = SERVING.model_version_prefix  # "nvda-v"


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Loaded:
    model: Any
    version: str
    sha256: str
    fell_back: bool
    errors: list[str] = field(default_factory=list)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


class Registry:
    def __init__(self, models_dir: str | Path):
        self.dir = Path(models_dir)
        self.manifest_path = self.dir / "manifest.json"
        self.current_path = self.dir / "current.json"

    # --- metadata ----------------------------------------------------------------
    def manifest(self) -> dict[str, Any]:
        if self.manifest_path.is_file():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"versions": {}}

    def current_version(self) -> str | None:
        if not self.current_path.is_file():
            return None
        try:
            return json.loads(self.current_path.read_text(encoding="utf-8")).get("version")
        except (OSError, ValueError):
            return None

    def next_version(self) -> str:
        nums = [int(v[len(PREFIX):]) for v in self.manifest()["versions"]
                if v.startswith(PREFIX) and v[len(PREFIX):].isdigit()]
        return f"{PREFIX}{max(nums, default=0) + 1}"

    # --- write -------------------------------------------------------------------
    def save(self, model: Any, entry: dict[str, Any], version: str | None = None) -> dict:
        """Write a new immutable artifact + manifest entry (does not change ``current``)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        version = version or self.next_version()
        path = self.dir / f"{version}.joblib"
        if path.exists():
            raise FileExistsError(f"{path} already exists; artifacts are immutable")
        joblib.dump(model, path)
        full = {"version": version, "path": path.as_posix(), "sha256": sha256_file(path),
                **entry}
        man = self.manifest()
        man["versions"][version] = full
        _write_json(self.manifest_path, man)
        return full

    def promote(self, version: str) -> None:
        entry = self.manifest()["versions"][version]
        previous = self.current_version()
        _write_json(self.current_path, {"version": version, "sha256": entry["sha256"],
                                        "previous": previous})
        man = self.manifest()
        man["current"] = version
        _write_json(self.manifest_path, man)

    # --- read --------------------------------------------------------------------
    def _load_verified(self, version: str) -> Loaded:
        entry = self.manifest()["versions"].get(version)
        if entry is None:
            raise ModelUnavailable(f"{version}: not in manifest")
        path = self.dir / f"{version}.joblib"
        if not path.is_file():
            raise ModelUnavailable(f"{version}: artifact missing")
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise ModelUnavailable(f"{version}: sha256 mismatch {digest} != {entry['sha256']}")
        try:
            obj = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - any unpickling failure = unusable
            raise ModelUnavailable(f"{version}: cannot load ({exc})") from exc
        return Loaded(obj, version, digest, fell_back=False)

    def load(self) -> Loaded:
        """Load ``current``; if corrupt/missing, the newest older valid version."""
        versions = list(self.manifest()["versions"])
        current = self.current_version()
        order = []
        if current in versions:
            order.append(current)
            order += [v for v in reversed(versions[: versions.index(current)])]
        elif current is None and versions:
            order = list(reversed(versions))
        errors: list[str] = []
        if current is not None and current not in versions:
            errors.append(f"{current}: current pointer names an unknown version")
            order = list(reversed(versions))
        for v in order:
            try:
                loaded = self._load_verified(v)
            except ModelUnavailable as exc:
                errors.append(str(exc))
                continue
            loaded.fell_back = v != current
            loaded.errors = errors
            return loaded
        raise ModelUnavailable("no valid model: " + "; ".join(errors or ["registry empty"]))
