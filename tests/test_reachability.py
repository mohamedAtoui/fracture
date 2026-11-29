import json
from pathlib import Path

from fracture.oracles.oracle import Finding, FindingKind, Reachability, Severity


class TestReachability:
    def test_findings_default_to_injected_state(self, tmp_path: Path) -> None:
        finding = Finding(FindingKind.CRASH, Severity.HIGH, "example", "crash", id="fixture")
        assert finding.reachability is Reachability.ARBITRARY_STATE
        artifact = json.loads(finding.save(tmp_path).read_text())
        assert artifact["reachability"] == "arbitrary_internal_state"
