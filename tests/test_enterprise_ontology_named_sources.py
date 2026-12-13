"""Named queries and metrics must use the same registered sources."""

import pytest

from app.rag.kg.enterprise_ontology.definition import NamedQueryDefinition
from app.rag.kg.enterprise_ontology.queries import run_named_query
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources


def test_named_query_reads_both_authorized_tables_and_reports_both_documents(registered_sources):
    sources = registered_sources
    sources.opt_in()
    sources.freeze()
    sources.definition.named_queries["total"] = NamedQueryDefinition(
        label="订单金额",
        description="汇总已授权的订单金额",
        objects=["order"],
        sql='SELECT SUM(amount) AS amount FROM "order"',
    )

    def execute(document_ids=None):
        return run_named_query(
            sources.db,
            definition=sources.definition,
            tenant_id=sources.tenant_id,
            account_id="reader",
            query_id="total",
            parameters={},
            document_ids=document_ids,
        )

    result = execute()
    assert result.rows == [[37]]
    assert result.asset_ids == sources.assets
    assert result.document_ids == [doc.id for doc in sources.documents]
    with pytest.raises(PermissionError):
        execute([sources.documents[0].id])
    sources.replay()
    with pytest.raises(ValueError, match="duplicate"):
        execute()
