"""Where things live, and what the server is configured to do.

`server-config.json` is the one document; `Settings` is its validated reading. The file is written only by the server
(`configfile.write`), and the menubar app reads the port out of it and never writes it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PORT = 8870
CONFIG_NAME = "server-config.json"
BUNDLE_ID = "com.exalandru.qmc"


def home() -> Path:
    """Data root: configuration, tracks, and each engine's checkpoints. Named after the app's bundle identifier."""
    override = os.environ.get("QMC_HOME")
    root = Path(override).expanduser() if override else Path.home() / "Library/Application Support" / BUNDLE_ID
    root.mkdir(parents=True, exist_ok=True)
    return root


def config_path() -> Path:
    return home() / CONFIG_NAME


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Loopback only, deliberately: the composer page has no login of its own, so listening beyond this machine would
    #: publish it. The dashboard has a password; the composer would need a second gate before this becomes a setting.
    host: Literal["127.0.0.1"] = "127.0.0.1"
    port: int = Field(DEFAULT_PORT, ge=1024, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    #: Seconds of idleness after which the loaded models are released. 0 keeps them for as long as the server lives.
    idle_unload_s: int = Field(900, ge=0, le=86400)


class StorageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Where engine checkpoints live. Empty means `<data dir>/engines`.
    models_dir: str = ""
    #: Where generated tracks live. Empty means `<data dir>/tracks`.
    tracks_dir: str = ""


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: ServerSettings = Field(default_factory=ServerSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)

    @property
    def models_root(self) -> Path:
        path = Path(self.storage.models_dir).expanduser() if self.storage.models_dir else home() / "engines"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def tracks_root(self) -> Path:
        path = Path(self.storage.tracks_dir).expanduser() if self.storage.tracks_dir else home() / "tracks"
        path.mkdir(parents=True, exist_ok=True)
        return path


class ConfigError(ValueError):
    """The configuration file exists and cannot be used."""


def load_settings(path: Path | None = None) -> Settings:
    """Read and validate the document. No file is a valid state: every default applies."""
    from qmc import configfile

    try:
        document = configfile.read(path)
    except configfile.ConfigWriteError as exc:
        raise ConfigError(str(exc)) from exc
    try:
        return Settings.model_validate(document)
    except ValueError as exc:
        raise ConfigError(f"{path or config_path()} is not a valid configuration: {exc}") from exc


# The settings the running process resolved at start. Engines take their checkpoint directory from here, and the child
# process that downloads a model loads the same document, so the Storage setting reaches both.
_current: Settings | None = None


def current() -> Settings:
    global _current
    if _current is None:
        _current = load_settings()
    return _current


def activate(settings: Settings) -> None:
    global _current
    _current = settings


def engine_dir(engine_id: str) -> Path:
    d = current().models_root / engine_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def tracks_dir() -> Path:
    return current().tracks_root
