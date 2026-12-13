"""Review a failed pip-audit report for the temporary main-push exception."""

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

EXPIRES = date(2027, 1, 12)
ADVISORIES = {"PYSEC-2026-4403", "PYSEC-2026-4404", "PYSEC-2026-4405", "PYSEC-2026-4406"}


def accepts_failed_audit(report: dict, today: date) -> bool:
    deferred = set()
    blocked = False
    for dependency in report["dependencies"]:
        name = dependency["name"]
        if "skip_reason" in dependency:
            print(f"Unscanned dependency {name}: {dependency['skip_reason']}")
            blocked = True
            continue
        version = dependency["version"]
        eligible = today < EXPIRES and name == "orjson" and version == "3.13.0"
        for finding in dependency["vulns"]:
            advisory = finding["id"]
            fixes = finding["fix_versions"]
            if eligible and advisory in ADVISORIES and fixes == []:
                deferred.add(advisory)
            else:
                print(f"Blocking advisory {advisory} in {name} {version}, fixed versions: {fixes}")
                blocked = True

    if deferred:
        print(
            f"::warning title=Temporary orjson 3.13.0 exception::"
            f"{', '.join(sorted(deferred))} remain unfixed. Review before {EXPIRES} UTC."
        )
    return bool(deferred) and not blocked


if __name__ == "__main__":
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.exit(0 if accepts_failed_audit(report, datetime.now(UTC).date()) else 1)
