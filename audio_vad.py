"""
音声キャプチャ + silero-VAD による発話区間検出

VADIterator が "発話開始" / "発話終了" イベントを返すたびにバッファを操作し、
発話終了時に完全な音声セグメントを threading.Queue へ投入する。
"""

import queue
import threading
import numpy as np
import sounddevice as sd
import torch
from silero_vad import load_silero_vad, VADIterator

from config import Config


class AudioCaptureVAD:
    def __init__(self, out_queue: queue.Queue, cfg: Config):
        self.out_queue = out_queue
        self.cfg = cfg

        print("Loading silero-VAD...")
        model = load_silero_vad()
        self.vad_iter = VADIterator(
            model,
            sampling_rate=cfg.sample_rate,
            threshold=0.5,
            min_silence_duration_ms=cfg.speech_pad_ms,
        )

        self._speech_buf: list[np.ndarray] = []
        self._lock = threading.Lock()

    def run(self):
        """ブロッキング。別スレッドで呼ぶ。"""
        cfg = self.cfg
        min_samples = int(cfg.sample_rate * cfg.min_speech_ms / 1000)
        max_samples = int(cfg.sample_rate * cfg.max_speech_ms / 1000)

        def callback(indata: np.ndarray, frames: int, time, status):
            if status:
                print(f"[audio] {status}")
            chunk = indata[:, 0].copy()  # mono, float32

            # VADIterator は torch.Tensor を期待する
            tensor = torch.from_numpy(chunk)
            with self._lock:
                event = self.vad_iter(tensor, return_seconds=False)

            if event:
                if "start" in event:
                    self._speech_buf = []
                if "end" in event:
                    audio = np.concatenate(self._speech_buf) if self._speech_buf else np.array([], dtype=np.float32)
                    if len(audio) >= min_samples:
                        self.out_queue.put(audio)
                    self._speech_buf = []

            # 発話中はバッファへ蓄積
            if self._speech_buf is not None or event and "start" in event:
                self._speech_buf.append(chunk)

                # 長すぎる発話は強制分割
                total = sum(len(b) for b in self._speech_buf)
                if total >= max_samples:
                    audio = np.concatenate(self._speech_buf)
                    self.out_queue.put(audio)
                    self._speech_buf = []
                    self.vad_iter.reset_states()

        print(f"Opening audio input (device={cfg.input_device!r}, "
              f"chunk={cfg.vad_chunk_size} samples)...")
        with sd.InputStream(
            samplerate=cfg.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=cfg.vad_chunk_size,
            device=cfg.input_device,
            callback=callback,
        ):
            print("Audio capture started. Ctrl-C to stop.")
            threading.Event().wait()  # ブロック（デーモンスレッドなので終了時に自動停止）

    def list_devices(self):
        """デバッグ用: 利用可能なオーディオデバイス一覧を表示"""
        print(sd.query_devices())
