#GPT5.4 generated code -> handles audio output using the RAVE decoder.
#The prompt was to implement audio output based on the RAVE recoder, must be real-time to work in
#conjunction with the webcam input.

from __future__ import annotations

import queue
import threading
import time

import numpy as np
import sounddevice as sd

from sonifier.rave import BaseDecoder

# Samples to crossfade at each block boundary. Short enough to be inaudible
# as a smear, long enough to eliminate the click from discontinuous block edges.
_CROSSFADE_LEN = 256

#launch producer thread and sounddevice stream
class AudioOutput:
    def __init__(self, decoder: BaseDecoder, sample_rate: int | None = None) -> None:
        self.decoder = decoder
        self.sample_rate = sample_rate or decoder.info.sample_rate
        self.block_size = decoder.info.block_size
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=14)
        self._lock = threading.Lock()
        self._current_latent = np.zeros(decoder.info.latent_channels, dtype=np.float32)
        self._current_gain = 0.0
        self._running = False
        self._stream: sd.OutputStream | None = None
        self._producer_thread: threading.Thread | None = None
        self._prev_tail: np.ndarray | None = None

    def start(self) -> None:
        if self._running:
            return

        self._running = True
        self._prev_tail = None
        self._prime_queue()
        self._producer_thread = threading.Thread(target=self._producer_loop, daemon=True)
        self._producer_thread.start()
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._producer_thread is not None:
            self._producer_thread.join(timeout=0.5)
            self._producer_thread = None
        self._clear_queue()

    def update(self, latent_vector: np.ndarray, gain: float) -> None:
        with self._lock:
            self._current_latent = np.asarray(latent_vector, dtype=np.float32).copy()
            self._current_gain = float(gain)

    def _prime_queue(self) -> None:
        for _ in range(4):
            self._queue.put(self._render_block())

    def _producer_loop(self) -> None:
        while self._running:
            if self._queue.qsize() >= 10:
                time.sleep(0.002)
                continue
            self._queue.put(self._render_block())

    def _render_block(self) -> np.ndarray:
        with self._lock:
            latent_vector = self._current_latent.copy()
            gain = self._current_gain

        audio_block = self.decoder.decode_block(latent_vector)
        audio_block = np.clip(audio_block * gain, -1.0, 1.0).astype(np.float32)

        if self._prev_tail is not None:
            fade_in = np.linspace(0.0, 1.0, _CROSSFADE_LEN, dtype=np.float32)
            audio_block[:_CROSSFADE_LEN] = (
                self._prev_tail * (1.0 - fade_in) + audio_block[:_CROSSFADE_LEN] * fade_in
            )
        else:
            audio_block[:_CROSSFADE_LEN] *= np.linspace(0.0, 1.0, _CROSSFADE_LEN, dtype=np.float32)

        self._prev_tail = audio_block[-_CROSSFADE_LEN:].copy()
        return audio_block

    def _audio_callback(self, outdata, frames, time_info, status) -> None:
        del time_info
        del status
        try:
            audio_block = self._queue.get_nowait()
        except queue.Empty:
            audio_block = np.zeros(self.block_size, dtype=np.float32)

        if len(audio_block) < frames:
            padded_block = np.zeros(frames, dtype=np.float32)
            padded_block[: len(audio_block)] = audio_block
            audio_block = padded_block

        outdata[:, 0] = audio_block[:frames]

    def _clear_queue(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break