"""Load the pinned public RWKV-7 checkpoint for the local experiments."""

from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path


CHECKPOINT = "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth"
CHECKPOINT_SHA256 = "23e13ff62ac6f80b28910ffc230324939e80ddb00b98f892a5951c0da071e700"
CHECKPOINT_BYTES = 3_055_062_345
RWKV_VERSION = "0.8.32"
VOCABULARY = "rwkv_vocab_v20230424"
MODEL_PATH = Path(os.environ.get("DBA_RWKV_MODEL", Path(__file__).resolve().parents[2] / "models" / CHECKPOINT))


def checkpoint_identity(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RWKV checkpoint not found: {path}. See README.md for the download.")
    stat = path.stat()
    if stat.st_size != CHECKPOINT_BYTES:
        raise ValueError(f"Unexpected RWKV checkpoint size: {stat.st_size}")
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    current = path.stat()
    if (stat.st_mtime_ns, stat.st_size) != (current.st_mtime_ns, current.st_size):
        raise RuntimeError("The checkpoint changed while reading it")
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected RWKV checkpoint SHA-256: {digest.hexdigest()}")
    return {"sha256": CHECKPOINT_SHA256, "bytes": CHECKPOINT_BYTES, "architecture": "RWKV-7",
            "strategy": "cuda:0 bf16", "tokenizer": VOCABULARY, "rwkv_package": RWKV_VERSION}


class TorchEngine:
    def __init__(self, checkpoint, *, identity=None):
        import torch
        if version("rwkv") != RWKV_VERSION:
            raise RuntimeError(f"Install rwkv=={RWKV_VERSION} before running this experiment.")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The RWKV experiments require an NVIDIA GPU with CUDA and BF16 support.")
        path = Path(checkpoint).resolve()
        self.identity = checkpoint_identity(path) if identity is None else identity
        os.environ["RWKV_V7_ON"] = "1"
        os.environ["RWKV_CUDA_ON"] = "0"
        os.environ["RWKV_DE_VERSION"] = "0"
        from rwkv.model import RWKV
        from rwkv.utils import PIPELINE

        self.model = RWKV(model=str(path.with_suffix("")), strategy="cuda:0 bf16")
        self.pipeline = PIPELINE(self.model, VOCABULARY)
        if any(x.device.type != "cuda" or x.dtype != torch.bfloat16 for x in self.model.z.values()):
            raise RuntimeError("The checkpoint weights did not load as CUDA BF16.")

