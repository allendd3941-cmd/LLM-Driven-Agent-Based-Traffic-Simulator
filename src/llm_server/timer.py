"""Timing decorator for LLM calls.

Logs start, duration and a periodic heartbeat at DEBUG; the engine reports overall progress at INFO.
"""

import logging
import threading
import time

logger = logging.getLogger(__name__)


def time_counter(func):
    def _heartbeat(start_time, done_event, label, interval=30):
        while not done_event.wait(interval):
            logger.debug("⏳ %s 仍在等待 LLM 回應… 已 %.0fs", label, time.perf_counter() - start_time)

    def wrapper(url, payload, file_name: str):
        done_event = threading.Event()
        start_time = time.perf_counter()
        timer_thread = threading.Thread(
            target=_heartbeat, args=(start_time, done_event, file_name), daemon=True
        )
        timer_thread.start()
        logger.debug("▶ %s 送出 LLM 請求", file_name)
        try:
            return func(url, payload)
        finally:
            done_event.set()
            timer_thread.join(timeout=1)
            logger.debug("✓ %s · %.2fs", file_name, time.perf_counter() - start_time)

    return wrapper
