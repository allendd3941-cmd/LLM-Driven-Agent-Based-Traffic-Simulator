"""Thin FastAPI / WebSocket presentation layer.

Handlers hold no simulation logic; the engine owns all state. They receive control commands, run
engine.step in a background thread and push state snapshots.
"""

from __future__ import annotations

from .app import app, create_app

__all__ = ["app", "create_app"]
