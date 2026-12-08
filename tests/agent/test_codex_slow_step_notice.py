"""The startup notice helper posts only for slow steps, never after them."""
from __future__ import annotations

import threading
import time

from agent.codex_runtime import _SlowStepNotice


class _Agent:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.lock = threading.Lock()

    def _emit_status(self, text: str) -> None:
        with self.lock:
            self.lines.append(text)


def test_fast_step_posts_nothing_even_after_the_delay_passes():
    agent = _Agent()
    with _SlowStepNotice(agent, 0.05, "slow") as notice:
        pass
    time.sleep(0.15)
    assert agent.lines == []
    assert notice.fired is False


def test_slow_step_posts_once_and_reports_elapsed():
    agent = _Agent()
    with _SlowStepNotice(agent, 0.02, "slow") as notice:
        time.sleep(0.15)
    time.sleep(0.05)
    assert agent.lines == ["slow"]
    assert notice.fired is True
    assert notice.elapsed >= 0.15


def test_no_delay_means_no_notice():
    agent = _Agent()
    with _SlowStepNotice(agent, None, "slow") as notice:
        time.sleep(0.05)
    assert agent.lines == [] and notice.fired is False


def test_a_failing_step_still_cancels_the_notice():
    agent = _Agent()
    try:
        with _SlowStepNotice(agent, 0.05, "slow"):
            raise RuntimeError("snapshot failed")
    except RuntimeError:
        pass
    time.sleep(0.15)
    assert agent.lines == []
