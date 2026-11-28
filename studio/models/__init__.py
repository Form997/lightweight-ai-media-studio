"""Clean-room ~100 MB multimodal neural modules and lazy ModelManager."""

from studio.models.character_id import CharCrossAdapter, CharEncoder, CharacterIDBundle
from studio.models.conditioner import DeterministicByteTokenizer, SharedConditioner
from studio.models.image_gen import ImageGenBundle, ImgFlowUNet, ImgVAE
from studio.models.music_audio import MelGenerator, MelToWaveVocoder, MusicAudioBundle
from studio.models.registry import MODULE_SPECS, ModelManager, ModuleSpec, build_module
from studio.models.scenery_layer import SCENERY_LAYER_MODES, SceneryLayerNet
from studio.models.video_motion import TemporalMotionNet

__all__ = [
    "MODULE_SPECS",
    "SCENERY_LAYER_MODES",
    "CharCrossAdapter",
    "CharEncoder",
    "CharacterIDBundle",
    "DeterministicByteTokenizer",
    "ImageGenBundle",
    "ImgFlowUNet",
    "ImgVAE",
    "MelGenerator",
    "MelToWaveVocoder",
    "ModelManager",
    "ModuleSpec",
    "MusicAudioBundle",
    "SceneryLayerNet",
    "SharedConditioner",
    "TemporalMotionNet",
    "build_module",
]
