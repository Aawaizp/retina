"""Background decisions can wake the shared store clock without jumping ahead."""

import json
import threading
from types import SimpleNamespace

from retina.engine.live import LiveStream


def test_completion_wakes_clock_before_next_scheduled_event(tmp_path):
    stream = LiveStream(tmp_path, SimpleNamespace(store=None), clock_rate=1)
    try:
        assert stream.pace(0, 360) == 360
        wake = threading.Event()
        timer = threading.Timer(0.1, wake.set)
        timer.start()
        actual = stream.pace_until(0, 370, wake)
        timer.join()
        assert 360 < actual < 361
        saved = json.loads((tmp_path / "clock.json").read_text())
        assert abs(saved["minute"] - actual) < 0.001
        assert wake.is_set()  # The scheduler owns the signal and clears it.
    finally:
        stream.close()


def test_completion_wakes_paused_clock_without_advancing_it(tmp_path):
    stream = LiveStream(tmp_path, SimpleNamespace(store=None), clock_rate=5)
    try:
        stream.pace(0, 360)
        stream.paused = True
        (tmp_path / "control.json").write_text('{"paused": true, "rate": 1}', encoding="utf-8")
        wake = threading.Event()
        timer = threading.Timer(0.1, wake.set)
        timer.start()
        actual = stream.pace_until(0, 370, wake)
        timer.join()
        assert actual == 360 and stream.paused and stream.rate == 1
    finally:
        stream.close()


def test_existing_nowait_control_still_reaches_scheduled_time(tmp_path):
    stream = LiveStream(tmp_path, SimpleNamespace(store=None))
    try:
        stream.pace(0, 360)
        (tmp_path / "nowait").touch()
        assert stream.pace(0, 500) == 500
    finally:
        stream.close()
