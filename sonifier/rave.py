#RAVE decoder

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

torch.set_num_threads(1)

#active decoder
@dataclass(frozen=True)
class DecoderInfo:
    name: str
    model_path: Path
    latent_channels: int
    block_size: int
    sample_rate: int

class BaseDecoder:
    info: DecoderInfo

    def decode_block(self, latent_vector: np.ndarray) -> np.ndarray:
        raise NotImplementedError

#load .ts RAVE model -> decode latent vector to audio block
class TorchScriptRaveDecoder(BaseDecoder):
    def __init__(self, model_path: Path, sample_rate: int = 44_100, context_frames: int = 8) -> None:
        self.model_path = model_path
        self.context_frames = context_frames
        self.model = torch.jit.load(str(model_path), map_location="cpu")
        self.model.eval()
        with torch.inference_mode():
            encoded = self.model.encode(torch.zeros(1, 1, 4_096))
            latent_channels = int(encoded.shape[1])
            decoded = self.model.decode(torch.zeros(1, latent_channels, 1))
        self._latent_history = np.zeros((latent_channels, context_frames), dtype=np.float32)
        for _sr_attr in ("sr", "sampling_rate"):    #check model for sample rate
            try:
                detected_sr = int(getattr(self.model, _sr_attr))
                if detected_sr > 0:
                    sample_rate = detected_sr
                    break
            except (AttributeError, RuntimeError):
                pass
        self.info = DecoderInfo(
            name=model_path.stem,
            model_path=model_path,
            latent_channels=latent_channels,
            block_size=int(decoded.shape[-1]),
            sample_rate=sample_rate,
        )

    def decode_block(self, latent_vector: np.ndarray) -> np.ndarray:
        latent_array = np.asarray(latent_vector, dtype=np.float32)
        if latent_array.shape[0] != self.info.latent_channels:
            raise ValueError(
                f"Expected latent with {self.info.latent_channels} channels, got {latent_array.shape[0]}."
            )

        self._latent_history[:, :-1] = self._latent_history[:, 1:]
        self._latent_history[:, -1] = latent_array

        latent_tensor = torch.from_numpy(self._latent_history).view(1, self.info.latent_channels, self.context_frames)
        with torch.inference_mode():
            audio_tensor = self.model.decode(latent_tensor).squeeze(0).squeeze(0).cpu()
        audio_array = audio_tensor.numpy().astype(np.float32)
        audio_block = audio_array[..., -self.info.block_size :]
        if audio_block.ndim > 1:    #some models output stereo, to simplify the audio output we convert to mono
            audio_block = np.mean(audio_block, axis=0)
        peak = float(np.max(np.abs(audio_block)))
        if peak > 1.0:
            audio_block = audio_block / peak
        return audio_block

#handle error
def build_decoder(model_path: Path | None) -> BaseDecoder:
    if model_path is None:
        raise ValueError("A TorchScript RAVE model path is required.")
    if not model_path.exists():
        raise FileNotFoundError(f"RAVE model not found: {model_path}")
    return TorchScriptRaveDecoder(model_path)