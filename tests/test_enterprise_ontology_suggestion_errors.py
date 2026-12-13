"""Provider output failures belong to generation, while caller errors stay visible."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.infrastructure.exceptions import MimirQError
from app.rag.kg.enterprise_ontology import suggestions
from app.rag.kg.enterprise_ontology.proposal import OntologyProposal


class ReplyClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    async def chat_with_schema(self, *_args, **_kwargs):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def valid_reply():
    return {"object_types": {"equipment": {"key": ["id"], "properties": {"id": "string"}}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["schema_echo", "invalid_json", "unknown_mapping", "empty_definition", "unexpected_field"])
async def test_invalid_model_suggestions_are_safe_upstream_errors(monkeypatch, failure):
    monkeypatch.setattr(suggestions, "list_ontology_assets", lambda *_args, **_kwargs: [])
    marker = "private-model-output-that-must-not-be-returned"
    if failure == "schema_echo":
        reply = OntologyProposal.model_json_schema()
    elif failure == "invalid_json":
        reply = ValueError(marker)
    elif failure == "unknown_mapping":
        reply = {**valid_reply(), "mappings": [{"object_type": "equipment", "asset_id": marker, "columns": {"id": "id"}}]}
    elif failure == "unexpected_field":
        reply = {**valid_reply(), "functions": {marker: {"executor": "not-supported"}}}
    else:
        reply = {"object_types": {}}
    client = ReplyClient(reply)
    request = suggestions.SuggestionRequest(ontology="fixture", dataset_id=uuid4(), sample="设备以编号标识。")
    with pytest.raises(MimirQError) as caught:
        await suggestions.suggest_ontology(None, tenant_id=uuid4(), account_id="reviewer", request=request, llm_client=client)
    assert caught.value.status_code == 502
    assert caught.value.error_code == "ONTOLOGY_SUGGESTION_INVALID"
    assert marker not in str(caught.value)
    assert client.calls == 1


@pytest.mark.asyncio
async def test_valid_model_proposal_is_still_built_without_a_retry(monkeypatch):
    monkeypatch.setattr(suggestions, "list_ontology_assets", lambda *_args, **_kwargs: [])
    client = ReplyClient(valid_reply())
    request = suggestions.SuggestionRequest(ontology="fixture", dataset_id=uuid4(), sample="设备以编号标识。")
    result = await suggestions.suggest_ontology(None, tenant_id=uuid4(), account_id="reviewer", request=request, llm_client=client)
    assert result.definition.object_types["equipment"].key == ["id"] and result.sources == []
    assert client.calls == 1


@pytest.mark.asyncio
async def test_invalid_selected_asset_stays_a_caller_error_before_model_use(monkeypatch):
    monkeypatch.setattr(suggestions, "list_ontology_assets", lambda *_args, **_kwargs: [])
    client = ReplyClient(valid_reply())
    request = suggestions.SuggestionRequest(ontology="fixture", dataset_id=uuid4(), asset_ids=["not-selected"])
    with pytest.raises(ValueError, match="Choose assets"):
        await suggestions.suggest_ontology(None, tenant_id=uuid4(), account_id="reviewer", request=request, llm_client=client)
    assert client.calls == 0


@pytest.mark.asyncio
async def test_model_receives_only_authorized_column_types(monkeypatch):
    asset = suggestions.AssetDescription(id="fixture-snapshot", label="equipment.csv", kind="snapshot")
    monkeypatch.setattr(suggestions, "list_ontology_assets", lambda *_args, **_kwargs: [asset])
    table = SimpleNamespace(columns=[{"name": "id", "dtype": "string"}, {"name": "amount", "dtype": "Int64"},
        {"name": "restricted", "dtype": "string"}])
    monkeypatch.setattr(suggestions, "authorized_snapshot", lambda *_args, **_kwargs: (None, table, {"id", "amount"}))

    class TypedClient(ReplyClient):
        async def chat_with_schema(self, messages, **kwargs):
            data = json.loads(messages[-1].content)
            [source] = data["assets"]
            assert source["columns"] == ["amount", "id"]
            assert source["column_types"] == {"id": "string", "amount": "Int64"}
            assert "restricted" not in source["column_types"]
            return await super().chat_with_schema(messages, **kwargs)

    client = TypedClient({**valid_reply(), "mappings": [{"object_type": "equipment", "asset_id": asset.id, "columns": {"id": "id"}}]})
    request = suggestions.SuggestionRequest(ontology="fixture", dataset_id=uuid4(), asset_ids=[asset.id])
    result = await suggestions.suggest_ontology(None, tenant_id=uuid4(), account_id="reviewer", request=request, llm_client=client)
    assert result.definition.bindings[0].identity_columns == ["id"] and client.calls == 1
