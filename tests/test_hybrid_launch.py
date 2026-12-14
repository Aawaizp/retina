"""Hybrid app launches are isolated from existing student-run data."""

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from retina.app import server


def test_hybrid_launch_uses_own_folder_and_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("RETINA_LIVE_ROOT", str(tmp_path))
    student = tmp_path / "retina_supercenter_student" / "view"
    student.mkdir(parents=True)
    (student / "keep.txt").write_text("keep", encoding="utf-8")
    hybrid = tmp_path / "retina_supercenter_hybrid" / "view"
    hybrid.mkdir(parents=True)
    (hybrid / "old.txt").write_text("old", encoding="utf-8")
    commands = []

    class Process:
        stdout = []

        def poll(self):
            return None

    def popen(args, **kwargs):
        commands.append(args)
        return Process()

    monkeypatch.setattr(server.subprocess, "Popen", popen)
    runner = server.Runner()
    runner.start(server.RunRequest(store="retina", mind="student", reset=True, view=True,
                                   wait_for_view=True, hybrid=True, hybrid_provider="gemini", clock_rate=20))
    state = runner.state()
    assert state["run"] == "retina_supercenter_hybrid"
    assert state["request"]["npc_limit"] == 5 and state["request"]["clock_rate"] == 20
    assert (student / "keep.txt").read_text() == "keep" and not hybrid.exists()
    assert "--hybrid" in commands[0] and commands[0][commands[0].index("--hybrid-provider") + 1] == "gemini"
    assert commands[0][commands[0].index("--npc-limit") + 1] == "5"
    assert "--live" in commands[0] and "--payments" not in commands[0]


@pytest.mark.parametrize("options", [
    {"mind": "fast", "view": True, "wait_for_view": True},
    {"mind": "student", "view": False, "wait_for_view": True},
    {"mind": "student", "view": True, "wait_for_view": False},
    {"mind": "student", "view": True, "wait_for_view": True, "npc_limit": 6},
])
def test_rejects_unsafe_hybrid_launch(options):
    with pytest.raises(HTTPException) as error:
        server.Runner().start(server.RunRequest(hybrid=True, **options))
    assert error.value.status_code == 422


def test_model_name_rejects_shell_metacharacters():
    with pytest.raises(ValidationError):
        server.RunRequest(hybrid_local_model="model;command")


def test_arrival_cap_preserves_explicit_sample_weight(monkeypatch):
    from types import SimpleNamespace
    from retina.engine import live

    traffic = {"enabled": True, "npc_scale": 1.0, "real_shoppers_per_week": 1000}
    monkeypatch.setattr(live, "TRAFFIC", traffic)
    monkeypatch.setattr(live.traffic, "enabled", lambda: True)
    monkeypatch.setattr(live.traffic, "summarize_traffic", lambda _: None)
    monkeypatch.setattr(live, "Simulation", lambda **_: SimpleNamespace(shoppers=SimpleNamespace(shopper_id=[1])))
    sim = live.open_store(scale=0.1, per_week=None, npc_limit=3)
    assert sim.traffic_settings["npc_scale"] == 0.1
    assert sim.traffic_settings["npc_limit"] == 3


def test_hybrid_run_supports_live_clock_controls_and_rejects_nowait(tmp_path, monkeypatch):
    monkeypatch.setenv("RETINA_LIVE_ROOT", str(tmp_path))

    class Running:
        request = {"hybrid": True}

        def busy(self):
            return True

        def state(self):
            return {"run": "retina_supercenter_hybrid", "running": True}

    monkeypatch.setattr(server, "runner", Running())
    assert server.control(server.ClockControl(rate=20, paused=False)) == {"rate": 20, "paused": False}
    control = tmp_path / "retina_supercenter_hybrid" / "view" / "control.json"
    assert '"rate":20' in control.read_text(encoding="utf-8")
    with pytest.raises(HTTPException) as nowait_error:
        server.nowait()
    assert nowait_error.value.status_code == 422
