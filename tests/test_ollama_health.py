"""The local model status check reports readiness without using remote URLs."""

import requests
from retina.app import server


def test_reports_installed_models_and_never_follows_redirects(monkeypatch):
    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, *, timeout, allow_redirects):
            assert self.trust_env is False
            assert url == "http://127.0.0.1:11434/api/tags"
            assert timeout == (0.5, 1.5) and allow_redirects is False
            class Response:
                status_code = 200

                def json(self):
                    return {"models": [{"name": "llama3.2:3b"}, {"name": "qwen3:4b"}]}
            return Response()

    monkeypatch.delenv("RETINA_OLLAMA_URL", raising=False)
    monkeypatch.setattr(requests, "Session", Session)
    assert any(route.path == "/health/ollama" for route in server.app.routes)
    assert server.ollama_health() == {
        "available": True, "models": ["llama3.2:3b", "qwen3:4b"], "reason": None}


def test_unavailable_or_remote_ollama_is_reported_without_exposing_details(monkeypatch):
    monkeypatch.setenv("RETINA_OLLAMA_URL", "http://example.com")
    assert not server.ollama_health()["available"]

    monkeypatch.delenv("RETINA_OLLAMA_URL")
    class Offline:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, *args, **kwargs):
            raise requests.Timeout("private details")

    monkeypatch.setattr(requests, "Session", Offline)
    result = server.ollama_health()
    assert not result["available"] and result["models"] == []
    assert "private details" not in result["reason"]
