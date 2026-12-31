from __future__ import annotations

import json
import httpx
import pytest
from fastapi.testclient import TestClient

import src.main as main
from src.main import (
    ChatMessage,
    GeminiProvider,
    ModelSettings,
    OllamaProvider,
    OpenAIChatCompletionsProvider,
    OpenAICompatibleProvider,
    app,
    create_provider,
)

client = TestClient(app)
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
WEBP = b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 16


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    main._request_history.clear()
    yield
    main._request_history.clear()


def test_home_health_static_and_favicon():
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert "LunAI" in home_res.text
    assert home_res.headers["X-Content-Type-Options"] == "nosniff"
    assert home_res.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in home_res.headers["Content-Security-Policy"]

    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/favicon.svg").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "max_upload_mb" in body


def test_rejects_non_image_type():
    response = client.post(
        "/api/ask",
        data={"question": "O que aparece?"},
        files={"image": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_rejects_invalid_image_signature():
    response = client.post(
        "/api/ask",
        data={"question": "O que aparece?"},
        files={"image": ("photo.png", b"not actually a PNG", "image/png")},
    )
    assert response.status_code == 415


def test_accepts_valid_webp_and_rejects_fake_riff():
    fake_riff = b"RIFF\x24\x00\x00\x00WAVE" + b"\x00" * 16
    bad = client.post(
        "/api/ask",
        data={"question": "O que aparece?"},
        files={"image": ("audio.webp", fake_riff, "image/webp")},
    )
    assert bad.status_code == 415

    good = client.post(
        "/api/ask",
        data={"question": "O que aparece?"},
        files={"image": ("foto.webp", WEBP, "image/webp")},
    )
    assert good.status_code == 200


def test_rejects_blank_question():
    response = client.post(
        "/api/ask",
        data={"question": "   "},
        files={"image": ("photo.png", PNG, "image/png")},
    )
    assert response.status_code == 400


def test_validates_chat_history_payload():
    bad_json = client.post(
        "/api/ask",
        data={"question": "E agora?", "history": "{invalido"},
        files={"image": ("photo.png", PNG, "image/png")},
    )
    assert bad_json.status_code == 400

    bad_role = client.post(
        "/api/ask",
        data={
            "question": "E agora?",
            "history": json.dumps([{"role": "system", "content": "hack"}]),
        },
        files={"image": ("photo.png", PNG, "image/png")},
    )
    assert bad_role.status_code == 400


def test_rate_limit_returns_retry_after(monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT_REQUESTS", 1)
    monkeypatch.setattr(main, "RATE_LIMIT_WINDOW_SECONDS", 60)
    main._request_history.clear()
    first = client.post(
        "/api/ask",
        data={"question": "   "},
        files={"image": ("photo.png", PNG, "image/png")},
    )
    second = client.post(
        "/api/ask",
        data={"question": "   "},
        files={"image": ("photo.png", PNG, "image/png")},
    )
    assert first.status_code == 400
    assert second.status_code == 429
    assert "Retry-After" in second.headers


def test_stream_endpoint_fallback_without_provider(monkeypatch):
    monkeypatch.setattr(main, "provider", None)
    res = client.post(
        "/api/ask/stream",
        data={"question": "Descreva a cena"},
        files={"image": ("photo.png", PNG, "image/png")},
    )
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    events = [
        json.loads(line[5:].strip())
        for line in res.text.splitlines()
        if line.startswith("data:")
    ]
    assert any(e["type"] == "delta" for e in events)
    done_events = [e for e in events if e["type"] == "done"]
    assert len(done_events) == 1
    assert done_events[0]["status"] == "provider_not_configured"


@pytest.mark.anyio
async def test_gemini_provider_unary_and_streaming():
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "gem-secret"
        payload = json.loads(request.content.decode("utf-8"))
        captured_requests.append(payload)
        if payload.get("stream"):
            sse_body = (
                'event: step.start\n'
                'data: {"index":0,"step":{"type":"model_output","content":[]},"event_type":"step.start"}\n\n'
                'event: step.delta\n'
                'data: {"index":0,"delta":{"type":"text","text":"Vejo uma "},"event_type":"step.delta"}\n\n'
                'event: step.delta\n'
                'data: {"index":0,"delta":{"type":"text","text":"caneca azul."},"event_type":"step.delta"}\n\n'
                'event: done\n'
                'data: [DONE]\n\n'
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
        return httpx.Response(
            200,
            json={
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "Vejo uma caneca azul sobre a mesa."}],
                    }
                ]
            },
        )

    settings = ModelSettings("gemini", "gem-secret", "gemini-helium", "https://generativelanguage.googleapis.com/v1", 30, 500)
    provider = GeminiProvider(settings)
    history = [
        ChatMessage(role="user", content="O que há na foto?"),
        ChatMessage(role="assistant", content="Uma mesa."),
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        unary = await provider.answer("Qual a cor da caneca?", PNG, "image/png", history=history, client=mock_client)
        assert unary == "Vejo uma caneca azul sobre a mesa."

        chunks = [c async for c in provider.stream_answer("Qual a cor?", PNG, "image/png", client=mock_client)]
        assert "".join(chunks) == "Vejo uma caneca azul."

    assert captured_requests[0]["store"] is False
    assert "LunAI" in captured_requests[0]["system_instruction"]
    assert captured_requests[0]["input"][0]["type"] == "user_input"


@pytest.mark.anyio
async def test_openai_responses_and_chat_completions_providers():
    def responses_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert "LunAI" in payload["instructions"]
        if payload.get("stream"):
            sse = (
                'data: {"type":"response.output_text.delta","delta":"Texto "}\n\n'
                'data: {"type":"response.output_text.delta","delta":"extraído"}\n\n'
                'data: [DONE]\n\n'
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)
        return httpx.Response(
            200,
            json={"output": [{"content": [{"type": "output_text", "text": "Resposta OpenAI"}]}]},
        )

    oai_settings = ModelSettings("openai", "sk-test", "gpt-4o-mini", "https://api.openai.com/v1", 30, 500)
    oai = OpenAICompatibleProvider(oai_settings)
    async with httpx.AsyncClient(transport=httpx.MockTransport(responses_handler)) as mock_client:
        assert await oai.answer("Pergunta", PNG, "image/png", client=mock_client) == "Resposta OpenAI"
        streamed = "".join([c async for c in oai.stream_answer("Pergunta", PNG, "image/png", client=mock_client)])
        assert streamed == "Texto extraído"

    def chat_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["messages"][0]["role"] == "system"
        if payload.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Olá "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"mundo"}}]}\n\n'
                'data: [DONE]\n\n'
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Resposta Chat"}}]})

    chat_settings = ModelSettings("openai_chat", "sk-test", "gpt-4o-mini", "https://openrouter.ai/api/v1", 30, 500)
    chat_provider = OpenAIChatCompletionsProvider(chat_settings)
    async with httpx.AsyncClient(transport=httpx.MockTransport(chat_handler)) as mock_client:
        assert await chat_provider.answer("Pergunta", PNG, "image/png", client=mock_client) == "Resposta Chat"
        streamed_chat = "".join([c async for c in chat_provider.stream_answer("Pergunta", PNG, "image/png", client=mock_client)])
        assert streamed_chat == "Olá mundo"


@pytest.mark.anyio
async def test_ollama_provider_unary_and_streaming():
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["messages"][0]["role"] == "system"
        if payload.get("stream"):
            ndjson = (
                '{"message":{"content":"Cena "},"done":false}\n'
                '{"message":{"content":"urbana."},"done":true}\n'
            )
            return httpx.Response(200, text=ndjson)
        return httpx.Response(200, json={"message": {"content": "Cena urbana diurna."}})

    settings = ModelSettings("ollama", "", "llama3.2-vision:11b", "http://127.0.0.1:11434", 30, 500)
    ollama = OllamaProvider(settings)
    async with httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler)) as mock_client:
        assert await ollama.answer("O que vê?", PNG, "image/png", client=mock_client) == "Cena urbana diurna."
        streamed = "".join([c async for c in ollama.stream_answer("O que vê?", PNG, "image/png", client=mock_client)])
        assert streamed == "Cena urbana."


def test_create_provider_substitutes_deprecated_gemini_models(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "gemini")
    monkeypatch.setenv("MODEL_NAME", "gemini-2.0-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    instance = create_provider()
    assert isinstance(instance, GeminiProvider)
    assert instance.settings.model == "gemini-helium"
