"""web — 薄的 FastAPI / WebSocket 展示層。

handler 不含模擬邏輯（狀態由引擎擁有），只負責：接收控制指令 →
在背景執行緒呼叫 engine.step → 推送狀態快照。
"""

from __future__ import annotations

from .app import app, create_app

__all__ = ["app", "create_app"]
