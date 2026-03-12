from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Audio ---
    # None = システムデフォルトマイク
    # PipeWire/PulseAudioのモニターソースを指定するとZoom/Meetの出力音声も取れる
    # 例: "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor"
    input_device: str | None = None
    sample_rate: int = 16000
    vad_chunk_size: int = 512          # silero-vad: 16kHz で 512 = ~32ms
    speech_pad_ms: int = 400           # 発話終端判定の余白
    min_speech_ms: int = 300           # これ以下の発話はノイズとして無視
    max_speech_ms: int = 30_000        # 強制分割する最大発話長

    # --- STT (faster-whisper) ---
    # "tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"
    whisper_model: str = "small"
    whisper_device: str = "cpu"        # GPUがある場合は "cuda"
    whisper_compute: str = "int8"      # CPU向け量子化
    beam_size: int = 3

    # --- Translation (NLLB-200) ---
    translation_model: str = "facebook/nllb-200-distilled-600M"
    # 対応言語コード (検出された言語 → 翻訳先)
    lang_map: dict = field(default_factory=lambda: {
        "ja": ("jpn_Jpan", "eng_Latn"),  # 日本語 → 英語
        "en": ("eng_Latn", "jpn_Jpan"),  # 英語 → 日本語
    })

    # --- Server ---
    host: str = "127.0.0.1"
    port: int = 8765


config = Config()
