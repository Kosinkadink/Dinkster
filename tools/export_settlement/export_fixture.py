"""Replay decoded MiniMax inputs in the same worker as the video nodes."""

import ctypes
import hashlib
import json
import sys
from pathlib import Path

from dinkster_api.v1 import Input, Node, NodeSchema, Output
from dinkster_pack_helpers.declaration_types import AUDIO, IMAGE, INT
from dinkster_store.primitives import atomic_write, open_read
from dinkster_video import register_types as register_types
from dinkster_video.video_components import CreateVideo
from dinkster_video.video_save import SaveVideo


class Fixture(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="local.replay.fixture",
            display_name="Fixture",
            category="test",
            body=(Input("index", INT), Output("IMAGE", IMAGE), Output("AUDIO", AUDIO)),
        )

    @classmethod
    def execute(cls, *, index):
        import numpy as np
        import torch

        base = Path(sys.prefix).parent
        with open_read(base / "inputs.json", "r") as handle:
            files = json.load(handle)[str(index)]
        with open_read(Path(files[0]), "rb") as handle:
            images = np.load(handle, allow_pickle=False)
        with open_read(Path(files[1]), "rb") as handle:
            rate = int.from_bytes(handle.read(8), "little")
            audio = np.load(handle, allow_pickle=False)
        assert images.shape == (73, 1312, 736, 3) and audio.shape == (1, 2, 97600)
        assert rate == 32000 and images.dtype == audio.dtype == np.float32
        if index == 0:
            import av
            from dinkster_runtime.patcher import _find_ffi_library

            path = Path(_find_ffi_library()).resolve()
            cls.library = ctypes.CDLL(str(path))
            with open_read(path, "rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            modules = {
                k: v.__file__
                for k, v in sys.modules.items()
                if k.startswith(("dinkster", "av")) and getattr(v, "__file__", None)
            }
            atomic_write(
                base / "worker.json",
                json.dumps(
                    dict(modules=modules, library=str(path), sha256=digest, av=av.__version__)
                ),
            )
        return {
            "IMAGE": torch.from_numpy(images),
            "AUDIO": {"waveform": torch.from_numpy(audio), "sample_rate": rate},
        }


NODES = (Fixture, CreateVideo, SaveVideo)
