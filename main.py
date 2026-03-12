"""
エントリポイント

起動フロー:
  1. モデルをロード (Processor)
  2. 音声キャプチャスレッドを起動 (AudioCaptureVAD)
  3. uvicorn (FastAPI) をメインの asyncio ループで起動
  4. 非同期ワーカーが threading.Queue を監視し、
     発話セグメントを STT → 翻訳 → WebSocket broadcast する

実行:
  python main.py

オーディオデバイスの確認:
  python main.py --list-devices
"""

import asyncio
import queue
import threading
import sys

import uvicorn

from config import config
from audio_vad import AudioCaptureVAD
from processor import Processor
from server import app, broadcast

POLL_INTERVAL = 0.02  # 音声キューのポーリング間隔 (秒)


async def process_loop(audio_queue: queue.Queue, processor: Processor):
    """threading.Queue を非同期で監視して STT → 翻訳 → broadcast"""
    loop = asyncio.get_running_loop()
    while True:
        try:
            audio = audio_queue.get_nowait()
        except queue.Empty:
            await asyncio.sleep(POLL_INTERVAL)
            continue

        # STT + 翻訳をスレッドプールで実行（CPU負荷が高いので asyncio をブロックしない）
        result = await loop.run_in_executor(None, processor.process, audio)
        if result:
            await broadcast(result)


async def serve(cfg=config):
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=cfg.host,
            port=cfg.port,
            log_level="warning",
        )
    )
    await server.serve()


async def main():
    processor = Processor(config)
    audio_queue: queue.Queue = queue.Queue()

    capture = AudioCaptureVAD(audio_queue, config)
    audio_thread = threading.Thread(target=capture.run, daemon=True)
    audio_thread.start()

    print(f"\nWebSocket: ws://{config.host}:{config.port}/ws")
    print("Open overlay.html in Chrome, or add it as an OBS browser source.\n")

    await asyncio.gather(
        process_loop(audio_queue, processor),
        serve(config),
    )


if __name__ == "__main__":
    if "--list-devices" in sys.argv:
        AudioCaptureVAD(queue.Queue(), config).list_devices()
    else:
        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            print("\nStopped.")
