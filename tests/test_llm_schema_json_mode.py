"""OpenAI-compatible schema requests use protocol JSON mode and retain validation."""

import json

import httpx
import pytest

from app.rag.llm.client import OpenAIChatClient
from app.rag.llm.models import LLMMessage, LLMRole

SCHEMA = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}


@pytest.mark.asyncio
async def test_schema_request_sends_json_mode_and_keeps_task_and_budget():
    payloads = []

    def reply(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 1,
            "model": "fixture", "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"count":3}'}, "finish_reason": "stop"}]})

    transport = httpx.MockTransport(reply)
    sync = httpx.Client(transport=transport)
    async_client = httpx.AsyncClient(transport=transport)
    client = OpenAIChatClient(model_config={"model": "fixture", "api_key": "fixture-not-a-credential"},
        http_client=sync, http_async_client=async_client)
    messages = [LLMMessage(role=LLMRole.SYSTEM, content="Count the supplied objects."),
        LLMMessage(role=LLMRole.USER, content="There are three devices.")]
    try:
        value = await client.chat_with_schema(messages, response_schema=SCHEMA, temperature=0, max_tokens=64)
        assert value == {"count": 3} and len(payloads) == 1
        payload = payloads[0]
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["temperature"] == 0 and payload["max_completion_tokens"] == 64
        assert payload["messages"][-2:] == [{"role": str(message.role), "content": message.content} for message in messages]
        assert messages[0].content == "Count the supplied objects."
    finally:
        await client.aclose()
        await async_client.aclose()
        sync.close()


@pytest.mark.asyncio
async def test_explicit_response_format_is_preserved_and_nonfinite_output_still_fails():
    payloads = []

    def reply(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 1,
            "model": "fixture", "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"count":NaN}'}, "finish_reason": "stop"}]})

    transport = httpx.MockTransport(reply)
    sync = httpx.Client(transport=transport)
    async_client = httpx.AsyncClient(transport=transport)
    client = OpenAIChatClient(model_config={"model": "fixture", "api_key": "fixture-not-a-credential"},
        http_client=sync, http_async_client=async_client)
    explicit = {"type": "json_schema", "json_schema": {"name": "counter", "schema": SCHEMA}}
    try:
        with pytest.raises(ValueError, match="non-finite"):
            await client.chat_with_schema([LLMMessage(role=LLMRole.USER, content="Count devices.")],
                response_schema=SCHEMA, response_format=explicit)
        assert len(payloads) == 1 and payloads[0]["response_format"] == explicit
    finally:
        await client.aclose()
        await async_client.aclose()
        sync.close()
