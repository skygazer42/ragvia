"""Real PostgreSQL transaction, scope and request regressions for Wave5.

Opt in with RAGVIA_WAVE5_POSTGRES=1. The fixture creates/drops its own random
database in the already-running preview Postgres, without application lifespan.
"""

import asyncio
import os
import subprocess
import sys
from collections.abc import Iterator
from datetime import timedelta
from unittest.mock import patch
from uuid import UUID

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

from scripts.perf import pstack_wave5_bench as bench

pytestmark = pytest.mark.skipif(os.environ.get("RAGVIA_WAVE5_POSTGRES") != "1",
                                reason="Set RAGVIA_WAVE5_POSTGRES=1 to use isolated local PostgreSQL")


@pytest.fixture(scope="module")
def pg_engine(record_testsuite_property):
    from app.infrastructure.config import settings

    with pytest.MonkeyPatch.context() as overrides:
        overrides.setattr(settings, "AUTH_MODE", "jwt")
        overrides.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
        overrides.setattr(settings, "JWT_TENANT_CLAIM", "tenant_id")
        overrides.setattr(settings, "JWT_ENFORCE_TENANT_HEADER_MATCH", True)
        with bench.isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
            record_testsuite_property("wave5_database", cleanup["database"])
            bench.prepare_fixture(engine)
            yield engine
        record_testsuite_property("wave5_database_dropped", str(cleanup["dropped"]))
        assert cleanup["dropped"] and cleanup["remaining"] == 0


@pytest.fixture(autouse=True)
def clear_saved_rows(pg_engine) -> Iterator[None]:
    bench.clear_cases(pg_engine)
    yield
    bench.clear_cases(pg_engine)
    assert pg_engine.pool.checkedout() == 0


def case_count(engine) -> int:
    from app.models.evaluation.results import RagasRegressionCase

    with Session(engine) as db:
        return db.scalar(select(func.count()).select_from(RagasRegressionCase))


def test_benchmark_worker_rejects_an_unrelated_database_before_access(tmp_path) -> None:
    target = tmp_path / "must-not-exist.sqlite"
    completed = subprocess.run([sys.executable, str(bench.ROOT / "scripts/perf/pstack_wave5_bench.py"),
                                "--worker", "--output", str(tmp_path / "worker.json")],
                               env=dict(os.environ, DATABASE_URL="sqlite:///" + str(target)),
                               capture_output=True, text=True)
    assert completed.returncode != 0
    assert "requires a disposable ragvia_wave5_" in completed.stderr
    assert not target.exists()


def test_autosave_commits_all_fifty_rows_with_ordered_default_ids_in_one_insert(pg_engine) -> None:
    with bench.operation_counts(pg_engine) as counts, bench.benchmark_case(
            "conversation_autosave_50", pg_engine) as (run, check):
        counts.active = True
        response = run()
        counts.active = False
        check(response)
    assert counts.statements["INSERT"] == 1
    assert counts.rows["INSERT"] == 50
    assert counts.sessions == {"flush": 1, "commit": 1}


def test_message_collection_reads_all_authorized_rows_once_in_input_order(pg_engine) -> None:
    with bench.operation_counts(pg_engine) as counts, bench.benchmark_case(
            "conversation_message_reads_20", pg_engine) as (run, check):
        counts.active = True
        rows = run()
        counts.active = False
        assert check(rows) == bench.expected_turns()
    assert counts.statements["SELECT"] == 1
    assert counts.rows["message_entities"] == 200


def test_single_conversation_collection_keeps_one_database_request(pg_engine, monkeypatch) -> None:
    conversation_id = bench.CONVERSATIONS[0]
    expected = [(user, answer, str(conversation_id))
                for turn in range(5) for user, answer in [bench.turn_text(0, turn)]]
    monkeypatch.setattr(bench, "CONVERSATIONS", [conversation_id])
    monkeypatch.setattr(bench, "expected_turns", lambda: expected)
    with bench.operation_counts(pg_engine) as counts:
        proof = bench.dbapi_proof("conversation_message_reads_20", pg_engine, counts)
    assert proof["operations"]["rows"]["message_entities"] == 10
    assert proof["explicit_server_requests_lower_bound"] == 1


def test_empty_collector_preserves_no_query_behavior(pg_engine) -> None:
    from app.rag.evaluation.generation.test_generator import _collect_high_quality_conversation_turns

    with Session(pg_engine) as db, bench.operation_counts(pg_engine) as counts:
        counts.active = True
        assert _collect_high_quality_conversation_turns(
            db=db, tenant_id=bench.TENANT, scoped_conversations=[], quality_threshold=0.7) == []
        counts.active = False
    assert counts.statements == {}


def test_pairing_state_survives_fetch_boundary_and_does_not_cross_conversations(pg_engine) -> None:
    from app.models.conversations.chat import Conversation, Message
    from app.rag.evaluation.generation.test_generator import _collect_high_quality_conversation_turns

    first_id, second_id = UUID(int=950), UUID(int=951)
    latest_user = "Use the most recent user question and preserve it across the fetch boundary."
    expected_answer = "An assistant answer with enough detail to pass the quality check and real fixture citations."
    roles = [("assistant", expected_answer), ("user", "Earlier user question superseded by the next one.")]
    roles.extend(("tool", "interleaved tool event") for _ in range(497))
    roles.extend([("user", latest_user), ("system", "interleaved system event"),
                  ("assistant", expected_answer), ("assistant", expected_answer),
                  ("user", "An unanswered pending user must not pair with another conversation.")])
    with Session(pg_engine) as db:
        db.add_all([Conversation(id=conv_id, tenant_id=bench.TENANT, owner_account_id=bench.ACTOR, document_ids=[])
                    for conv_id in (first_id, second_id)])
        db.flush()
        db.add_all([Message(tenant_id=bench.TENANT, conversation_id=first_id, role=role, content=content,
                            citations=[{"chunk_id": "fixture"}],
                            created_at=bench.STAMP + timedelta(seconds=index))
                    for index, (role, content) in enumerate(roles)])
        db.add(Message(tenant_id=bench.TENANT, conversation_id=second_id, role="assistant",
                       content=expected_answer, citations=[{}], created_at=bench.STAMP))
        db.commit()
    try:
        with Session(pg_engine) as db:
            by_id = {row.id: row for row in db.scalars(select(Conversation).where(
                Conversation.id.in_([first_id, second_id])))}
            rows = _collect_high_quality_conversation_turns(db=db, tenant_id=bench.TENANT,
                    scoped_conversations=[by_id[second_id], by_id[first_id]], quality_threshold=1.0)
        assert rows == [(latest_user, expected_answer, first_id)]
    finally:
        with pg_engine.begin() as connection:
            connection.execute(Conversation.__table__.delete().where(Conversation.id.in_([first_id, second_id])))


def test_generation_deduplicates_ids_keeps_request_order_and_ignores_missing_scope(pg_engine) -> None:
    from app.rag.evaluation.generation import test_generator as generator

    first, second = bench.CONVERSATIONS[10], bench.CONVERSATIONS[2]
    expected = "\n\n".join(f"User: {user}\nAssistant: {answer}" for index in (10, 2)
                            for turn in range(5) for user, answer in [bench.turn_text(index, turn)])

    def model_boundary(*, conversation_text, num_questions):
        assert conversation_text == expected and num_questions == 50
        return generator._conversation_generated_questions(bench.generated_payload(1))

    with bench.api_client(pg_engine) as (client, runner, headers), patch.object(
            generator, "_generate_questions_from_conversation_text", side_effect=model_boundary) as model:
        response = runner.run(client.post(bench.ENDPOINT, headers=headers, json=bench.request_payload(
            conversation_ids=[str(first), str(UUID(int=999999)), str(second), str(first)], auto_save_as_cases=False)))
    assert response.status_code == 200 and response.json()["status"] == "completed"
    model.assert_called_once()
    assert case_count(pg_engine) == 0


def test_equal_timestamp_pair_retains_fixture_order(pg_engine) -> None:
    from app.models.conversations.chat import Conversation, Message
    from app.rag.evaluation.generation.test_generator import _collect_high_quality_conversation_turns

    conv_id = UUID(int=952)
    user, answer = bench.turn_text(30, 1)
    with Session(pg_engine) as db:
        db.add(Conversation(id=conv_id, tenant_id=bench.TENANT, owner_account_id=bench.ACTOR, document_ids=[]))
        db.flush()
        db.add_all([Message(tenant_id=bench.TENANT, conversation_id=conv_id, role=role, content=content,
                            citations=[{}], created_at=bench.STAMP)
                    for role, content in [("user", user), ("assistant", answer)]])
        db.commit()
    try:
        with Session(pg_engine) as db:
            rows = _collect_high_quality_conversation_turns(db=db, tenant_id=bench.TENANT,
                    scoped_conversations=[db.get(Conversation, conv_id)], quality_threshold=1.0)
        assert rows == [(user, answer, conv_id)]
    finally:
        with pg_engine.begin() as connection:
            connection.execute(Conversation.__table__.delete().where(Conversation.id == conv_id))


def test_authenticated_generation_preserves_questions_and_committed_row_relationships(pg_engine) -> None:
    with bench.benchmark_case("authenticated_generation_api", pg_engine) as (run, check):
        response = run()
        check(response)
    assert response["status"] == "completed"
    assert len(response["generated_questions"]) == len(response["saved_case_ids"]) == 50


@pytest.mark.parametrize("control, expected_status", [
    ("no_token", 401), ("bad_token", 401), ("nonmember", 403),
    ("foreign_owner", 403), ("private_dataset", 403), ("tenant_header_mismatch", 401),
])
def test_generation_denies_unauthorized_requests_before_model_or_insert(pg_engine, control, expected_status) -> None:
    from app.infrastructure.security.jwt_tokens import create_access_token
    from app.rag.evaluation.generation import test_generator as generator

    with bench.api_client(pg_engine) as (client, runner, original_headers):
        headers = dict(original_headers)
        payload = bench.request_payload()
        if control == "no_token":
            headers.pop("Authorization")
        elif control == "bad_token":
            headers["Authorization"] = "Bearer invalid-test-token"
        elif control == "nonmember":
            token, _ = create_access_token("nonmember", tenant_id=str(bench.TENANT))
            headers["Authorization"] = f"Bearer {token}"
        elif control == "foreign_owner":
            payload["conversation_ids"] = [str(bench.FOREIGN_OWNER)]
        elif control == "private_dataset":
            payload["conversation_ids"] = [str(bench.PRIVATE_DATASET)]
        elif control == "tenant_header_mismatch":
            headers["X-Tenant-ID"] = str(bench.OTHER_TENANT)
        with patch.object(generator, "_generate_questions_from_conversation_text",
                          side_effect=AssertionError("Unauthorized request reached model")) as model:
            response = runner.run(client.post(bench.ENDPOINT, headers=headers, json=payload))
        assert response.status_code == expected_status
        model.assert_not_called()
    assert case_count(pg_engine) == 0


@pytest.mark.parametrize("control", ["other_tenant", "low_quality"])
def test_empty_scoped_generation_has_no_model_calls_or_saved_rows(pg_engine, control) -> None:
    from app.infrastructure.security.jwt_tokens import create_access_token
    from app.rag.evaluation.generation import test_generator as generator

    with bench.api_client(pg_engine) as (client, runner, headers):
        payload = bench.request_payload()
        if control == "other_tenant":
            token, _ = create_access_token(bench.ACTOR, tenant_id=str(bench.OTHER_TENANT))
            headers = {"Authorization": f"Bearer {token}", "X-Tenant-ID": str(bench.OTHER_TENANT)}
        else:
            payload["conversation_ids"] = [str(bench.LOW_QUALITY)]
        with patch.object(generator, "_generate_questions_from_conversation_text") as model:
            response = runner.run(client.post(bench.ENDPOINT, headers=headers, json=payload))
        assert response.status_code == 200
        assert response.json() == {"status": "completed", "generated_questions": [], "saved_case_ids": [],
                                   "error_message": None}
        model.assert_not_called()
    assert case_count(pg_engine) == 0


def test_no_autosave_returns_generated_questions_without_writes(pg_engine) -> None:
    from app.rag.evaluation.generation import test_generator as generator

    questions = generator._conversation_generated_questions(bench.generated_payload(2))
    with bench.api_client(pg_engine) as (client, runner, headers), patch.object(
            generator, "_generate_questions_from_conversation_text", return_value=questions):
        response = runner.run(client.post(bench.ENDPOINT, headers=headers,
                                          json=bench.request_payload(auto_save_as_cases=False)))
    body = response.json()
    assert body["status"] == "completed" and len(body["generated_questions"]) == 2
    assert body["saved_case_ids"] == [] and case_count(pg_engine) == 0


def test_database_constraint_failure_rolls_back_whole_generated_set(pg_engine) -> None:
    from app.api.schemas.evaluation import TestGenFromConversationsRequest
    from app.api.v1.evaluation import routes
    from app.models.evaluation.results import RagasRegressionCase
    from app.rag.evaluation.generation import test_generator as generator

    with pg_engine.begin() as connection:
        connection.exec_driver_sql("ALTER TABLE ragas_regression_cases ADD CONSTRAINT wave5_reject_question "
                                   "CHECK (question <> 'wave5-reject')")
    try:
        # A committed unrelated row must survive the failed request's rollback.
        with Session(pg_engine) as db:
            db.add(RagasRegressionCase(tenant_id=bench.OTHER_TENANT, question="unrelated", created_by="other"))
            db.commit()
        questions = generator._conversation_generated_questions(bench.generated_payload(50))
        questions[25].question = "wave5-reject"
        with Session(pg_engine, autoflush=False, expire_on_commit=False) as db, patch.object(
                routes, "generate_questions_from_conversations", return_value=questions):
            response = routes.generate_test_cases_from_conversations(
                TestGenFromConversationsRequest(**bench.request_payload()),
                tenant_id=bench.TENANT, account_id=bench.ACTOR, db=db)
            assert db.is_active
        assert response.status == "failed" and response.generated_questions == response.saved_case_ids == []
        assert "wave5_reject_question" in response.error_message
        with Session(pg_engine) as db:
            rows = list(db.scalars(select(RagasRegressionCase)))
            assert [(row.tenant_id, row.question) for row in rows] == [(bench.OTHER_TENANT, "unrelated")]
    finally:
        with pg_engine.begin() as connection:
            connection.exec_driver_sql("ALTER TABLE ragas_regression_cases DROP CONSTRAINT wave5_reject_question")


def test_commit_failure_is_reported_and_rolls_back_every_generated_row(pg_engine) -> None:
    def fail_commit(_session):
        raise RuntimeError("wave5 commit rejected")

    with bench.benchmark_case("conversation_autosave_50", pg_engine) as (run, _check):
        event.listen(Session, "before_commit", fail_commit)
        try:
            response = run()
        finally:
            event.remove(Session, "before_commit", fail_commit)
    assert response == {"status": "failed", "generated_questions": [], "saved_case_ids": [],
                        "error_message": "wave5 commit rejected"}
    assert case_count(pg_engine) == 0


def test_cancellation_after_database_flush_propagates_and_rolls_back(pg_engine) -> None:
    def cancel_after_flush(_session, _context):
        raise asyncio.CancelledError()

    with bench.benchmark_case("conversation_autosave_50", pg_engine) as (run, _check):
        event.listen(Session, "after_flush", cancel_after_flush)
        try:
            with pytest.raises(asyncio.CancelledError):
                run()
        finally:
            event.remove(Session, "after_flush", cancel_after_flush)
    assert case_count(pg_engine) == 0


def test_mid_read_cancellation_propagates_and_releases_session(pg_engine) -> None:
    from app.models.conversations.chat import Conversation, Message
    from app.rag.evaluation.generation.test_generator import _collect_high_quality_conversation_turns

    loaded = 0

    def cancel_during_load(_message, _context):
        nonlocal loaded
        loaded += 1
        if loaded == 25:
            raise asyncio.CancelledError()

    event.listen(Message, "load", cancel_during_load)
    try:
        with pytest.raises(asyncio.CancelledError), Session(pg_engine) as db:
            conversations = list(db.scalars(select(Conversation).where(Conversation.id.in_(bench.CONVERSATIONS))))
            _collect_high_quality_conversation_turns(db=db, tenant_id=bench.TENANT,
                scoped_conversations=conversations, quality_threshold=1.0)
    finally:
        event.remove(Message, "load", cancel_during_load)
    assert loaded == 25 and pg_engine.pool.checkedout() == 0


def test_message_read_failure_stays_failed_without_model_or_writes(pg_engine) -> None:
    from app.rag.evaluation.generation import test_generator as generator

    def fail_messages(_connection, _cursor, statement, _parameters, _context, _many):
        if "FROM messages" in statement:
            raise RuntimeError("wave5 message read failed")

    event.listen(pg_engine, "before_cursor_execute", fail_messages)
    try:
        with bench.api_client(pg_engine) as (client, runner, headers), patch.object(
                generator, "_generate_questions_from_conversation_text") as model:
            response = runner.run(client.post(bench.ENDPOINT, headers=headers, json=bench.request_payload()))
        assert response.status_code == 200
        assert response.json() == {"status": "failed", "generated_questions": [], "saved_case_ids": [],
                                   "error_message": "wave5 message read failed"}
        model.assert_not_called()
    finally:
        event.remove(pg_engine, "before_cursor_execute", fail_messages)
    assert case_count(pg_engine) == 0


def test_concurrent_requests_own_sessions_and_return_disjoint_committed_ids(pg_engine) -> None:
    from app.models.evaluation.results import RagasRegressionCase
    from app.rag.evaluation.generation import test_generator as generator

    def model_boundary(**_kwargs):
        return generator._conversation_generated_questions(bench.generated_payload(50))

    with bench.api_client(pg_engine) as (client, runner, headers), patch.object(
            generator, "_generate_questions_from_conversation_text", side_effect=model_boundary):
        async def requests():
            return await asyncio.gather(*(client.post(bench.ENDPOINT, headers=headers, json=bench.request_payload())
                                          for _ in range(4)))

        responses = runner.run(requests())
    ids = []
    for response in responses:
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "completed" and len(body["saved_case_ids"]) == 50
        ids.extend(body["saved_case_ids"])
    assert len(ids) == len(set(ids)) == case_count(pg_engine) == 200
    with Session(pg_engine) as db:
        by_id = {str(row.id): row for row in db.scalars(select(RagasRegressionCase))}
        for response in responses:
            for case_id, question in zip(response.json()["saved_case_ids"],
                                          response.json()["generated_questions"], strict=True):
                row = by_id[case_id]
                assert row.tenant_id == bench.TENANT and row.created_by == bench.ACTOR
                assert (row.question, row.expected_answer, row.extra) == (
                    question["question"], question["expected_answer"], question["metadata"])
