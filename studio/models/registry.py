"""Module registry and lazy LRU ModelManager with SHA-256 verification and low-RAM eviction."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import torch
import torch.nn as nn

from studio.core.config import StudioConfig, load_config
from studio.core.hardware import check_memory_headroom, configure_runtime, release_memory
from studio.core.manifest import load_active_manifest, sha256_file
from studio.models.character_id import CharacterIDBundle
from studio.models.conditioner import SharedConditioner
from studio.models.image_gen import ImageGenBundle
from studio.models.music_audio import MusicAudioBundle
from studio.models.scenery_layer import SceneryLayerNet
from studio.models.video_motion import TemporalMotionNet


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    filename: str
    factory: Callable[[], nn.Module]
    description: str


MODULE_SPECS: dict[str, ModuleSpec] = {
    "cond_vocab": ModuleSpec(
        name="cond_vocab",
        filename="cond_vocab.pt",
        factory=SharedConditioner,
        description="Shared offline prompt/modality/scenery conditioner",
    ),
    "image_gen": ModuleSpec(
        name="image_gen",
        filename="image_gen.pt",
        factory=ImageGenBundle,
        description="64x64 ImgVAE + latent ImgFlowUNet",
    ),
    "character_id": ModuleSpec(
        name="character_id",
        filename="character_id.pt",
        factory=CharacterIDBundle,
        description="CharEncoder + CharCrossAdapter",
    ),
    "scenery_depth": ModuleSpec(
        name="scenery_depth",
        filename="scenery_depth.pt",
        factory=SceneryLayerNet,
        description="Near/Mid/Far/Custom scenery layer generator",
    ),
    "video_motion": ModuleSpec(
        name="video_motion",
        filename="video_motion.pt",
        factory=TemporalMotionNet,
        description="Temporal latent motion & 2x/4x interpolator",
    ),
    "music_audio": ModuleSpec(
        name="music_audio",
        filename="music_audio.pt",
        factory=MusicAudioBundle,
        description="MelGenerator + 22.05 kHz MelToWaveVocoder",
    ),
}


def build_module(name: str) -> nn.Module:
    if name not in MODULE_SPECS:
        raise KeyError(f"Unknown model module '{name}'. Valid: {list(MODULE_SPECS)}")
    return MODULE_SPECS[name].factory()


class ModelManager:
    """Lazy LRU cache loading pure state_dict .pt weights with optional SHA-256 verification."""

    def __init__(
        self,
        weights_dir: Path | str | None = None,
        max_loaded: int = 2,
        lazy_unload: bool = True,
        verify_manifest: bool = True,
        manifest_path: Path | str | None = None,
        config: StudioConfig | None = None,
    ) -> None:
        self.cfg = config or load_config()
        if weights_dir is None:
            self.weights_dir = self.cfg.resolve_path("active_weights_dir")
        else:
            self.weights_dir = Path(weights_dir).resolve()

        self.max_loaded = max(1, int(max_loaded))
        self.lazy_unload = bool(lazy_unload)
        self.verify_manifest = bool(verify_manifest)
        if manifest_path is not None:
            self.manifest_path: Path | None = Path(manifest_path).resolve()
        elif self.weights_dir == self.cfg.resolve_path("active_weights_dir"):
            default_manifest = self.cfg.resolve_path("active_manifest")
            self.manifest_path = default_manifest if default_manifest.is_file() else None
        else:
            self.manifest_path = None

        self._cache: OrderedDict[str, nn.Module] = OrderedDict()
        self._runtime_configured = False

    def _ensure_runtime(self) -> None:
        if not self._runtime_configured:
            configure_runtime(
                num_threads=self.cfg.runtime.num_threads,
                interop_threads=self.cfg.runtime.interop_threads,
                seed=self.cfg.runtime.deterministic_seed,
                deterministic=True,
            )
            self._runtime_configured = True

    def _expected_sha256(self, filename: str) -> str | None:
        if not self.verify_manifest or self.manifest_path is None or not self.manifest_path.is_file():
            return None
        manifest = load_active_manifest(self.manifest_path)
        return manifest.sha256_map.get(filename)

    def loaded_modules(self) -> list[str]:
        return list(self._cache.keys())

    def unload(self, name: str) -> bool:
        mod = self._cache.pop(name, None)
        if mod is not None:
            del mod
            release_memory()
            return True
        return False

    def unload_all(self) -> int:
        count = len(self._cache)
        self._cache.clear()
        if count > 0:
            release_memory()
        return count

    def _evict_if_needed(self) -> None:
        while len(self._cache) >= self.max_loaded:
            oldest_key, oldest_mod = self._cache.popitem(last=False)
            del oldest_mod
            release_memory()

    def load(self, name: str, allow_uninitialized: bool = False) -> nn.Module:
        if name not in MODULE_SPECS:
            raise KeyError(f"Unknown model module '{name}'")
        self._ensure_runtime()

        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]

        if self.lazy_unload:
            self._evict_if_needed()

        ok, _, _ = check_memory_headroom(
            min_free_mb=self.cfg.runtime.min_free_ram_warn_mb,
            max_process_rss_mb=self.cfg.runtime.max_process_ram_mb,
        )
        if not ok and self._cache:
            self.unload_all()

        spec = MODULE_SPECS[name]
        weight_path = self.weights_dir / spec.filename
        model = spec.factory()

        if weight_path.is_file():
            expected_sha = self._expected_sha256(spec.filename)
            if expected_sha is not None:
                actual_sha = sha256_file(weight_path)
                if actual_sha.lower() != expected_sha.lower():
                    raise ValueError(
                        f"SHA-256 mismatch for {weight_path}: expected {expected_sha}, got {actual_sha}"
                    )
            state = torch.load(weight_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        elif not allow_uninitialized:
            raise FileNotFoundError(f"Missing weight file for module '{name}': {weight_path}")

        model.eval()
        self._cache[name] = model
        return model

    def get(self, name: str, allow_uninitialized: bool = False) -> nn.Module:
        return self.load(name, allow_uninitialized=allow_uninitialized)

    @contextmanager
    def acquire(
        self,
        *names: str,
        allow_uninitialized: bool = False,
    ) -> Iterator[tuple[nn.Module, ...]]:
        loaded: list[nn.Module] = []
        try:
            for nm in names:
                loaded.append(self.load(nm, allow_uninitialized=allow_uninitialized))
            yield tuple(loaded)
        finally:
            if self.lazy_unload:
                for nm in names:
                    self.unload(nm)
