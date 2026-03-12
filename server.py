"""
FastAPI + WebSocket サーバー

- /ws  : ブラウザオーバーレイからの接続を受け付ける（複数同時接続可）
- /ping: ヘルスチェック用
"""

import asyncio
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()
_clients: set[WebSocket] = set()


@app.get("/ping")
async def ping():
    return {"status": "ok", "clients": len(_clients)}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    _clients.add(ws)
    print(f"[WS] client connected ({len(_clients)} total)")
    try:
        # 切断されるまで待機（メッセージ受信は不要だが keep-alive のため読み続ける）
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _clients.discard(ws)
        print(f"[WS] client disconnected ({len(_clients)} remaining)")


async def broadcast(payload: dict):
    """全クライアントへメッセージを送信する"""
    if not _clients:
        return
    data = json.dumps(payload, ensure_ascii=False)
    dead: list[WebSocket] = []
    for ws in list(_clients):
        try:
            await ws.send_text(data)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _clients.discard(ws)
