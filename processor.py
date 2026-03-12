"""
STT (faster-whisper) + 翻訳 (NLLB-200) モデルのラッパー

- Whisper で文字起こし & 言語検出
- 検出言語に応じて ja↔en を自動切り替え
- config.lang_map に未定義の言語は翻訳をスキップして原文のみ返す
"""

import numpy as np
from faster_whisper import WhisperModel
from transformers import pipeline as hf_pipeline

from config import Config


class Processor:
    def __init__(self, cfg: Config):
        print(f"Loading Whisper ({cfg.whisper_model}, {cfg.whisper_device}, {cfg.whisper_compute})...")
        self.whisper = WhisperModel(
            cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute,
        )

        print(f"Loading translation model ({cfg.translation_model})...")
        self.translator = hf_pipeline(
            "translation",
            model=cfg.translation_model,
        )
        self.lang_map = cfg.lang_map
        print("Models ready.")

    def process(self, audio: np.ndarray) -> dict | None:
        """
        Returns:
            {"original": str, "translated": str, "lang": str}
            or None if no speech detected
        """
        segments, info = self.whisper.transcribe(
            audio,
            beam_size=3,
            vad_filter=True,       # whisper 内蔵 VAD で無音フレームを除去
        )
        text = "".join(seg.text for seg in segments).strip()
        if not text:
            return None

        lang = info.language  # "ja", "en", etc.
        print(f"[STT] lang={lang}  text={text!r}")

        if lang not in self.lang_map:
            # 未対応言語は原文だけ返す
            return {"original": text, "translated": "", "lang": lang}

        src_lang, tgt_lang = self.lang_map[lang]
        result = self.translator(text, src_lang=src_lang, tgt_lang=tgt_lang)
        translated = result[0]["translation_text"]
        print(f"[TL]  {translated!r}")

        return {"original": text, "translated": translated, "lang": lang}
