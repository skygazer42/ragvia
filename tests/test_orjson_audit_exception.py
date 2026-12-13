from datetime import date

import pytest

from scripts.check_orjson_audit_exception import accepts_failed_audit


def _dependency():
    return {
        "name": "orjson",
        "version": "3.13.0",
        "vulns": [{"id": f"PYSEC-2026-{number}", "fix_versions": []} for number in range(4403, 4407)],
    }


def test_exception_warns_for_each_unfixed_advisory_and_expires_at_midnight_utc(capsys) -> None:
    dependency = _dependency()
    report = {"dependencies": [dependency, {"name": "pymilvus", "version": "2.6.11", "vulns": []}]}
    assert accepts_failed_audit(report, date(2027, 1, 11))
    warning = capsys.readouterr().out
    assert "::warning" in warning
    assert "2027-01-12" in warning
    for finding in dependency["vulns"]:
        assert finding["id"] in warning
    assert not accepts_failed_audit(report, date(2027, 1, 12))


@pytest.mark.parametrize(
    "other",
    [
        {**_dependency(), "name": "other"},
        {**_dependency(), "version": "3.13.1"},
        {**_dependency(), "vulns": [{"id": "PYSEC-2026-4403", "fix_versions": ["3.13.1"]}]},
        {**_dependency(), "vulns": [{"id": "PYSEC-2026-9999", "fix_versions": []}]},
        {"name": "skipped", "skip_reason": "audit service unavailable"},
    ],
)
def test_exception_never_masks_another_finding_or_incomplete_scan(other) -> None:
    assert not accepts_failed_audit({"dependencies": [_dependency(), other]}, date(2026, 12, 13))


def test_audit_process_failure_with_no_findings_still_fails() -> None:
    assert not accepts_failed_audit({"dependencies": []}, date(2026, 12, 13))
