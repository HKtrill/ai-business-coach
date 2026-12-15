"""Windows gate counts use pytest node IDs across suites, including overlapping marks."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import pytest

# These original real-data tests would rerun the PR 42 LR or EBM experiment.
REFITS = ["tests/realdata/test_pr42_temporal_validity.py::" + name for name in (
    "test_availability_is_the_reported_one", "test_no_unavailable_label_reaches_a_past_only_encoding",
    "test_the_lr_comparisons_are_the_reported_ones", "test_the_lag_consistent_arm_uses_only_outcomes_known_at_each_cutoff",
)] + ["tests/realdata/test_pr42_stage3_simplification.py::test_the_refitted_baseline_matches_the_accepted_records"]

SUITES = ("default", "realdata", "slow", "notebook")


class Report:
    def __init__(self):
        self.nodes = defaultdict(list)
        self.warnings = Counter()

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or not report.passed:
            status = "error" if report.failed and report.when != "call" else report.outcome
            self.nodes[report.nodeid].append(status)

    def pytest_collectreport(self, report):
        if report.failed:
            self.nodes[report.nodeid].append("error")

    def pytest_warning_recorded(self, warning_message):
        self.warnings[warning_message.category.__name__] += 1


def run(folder, suite):
    report = Report()
    start = perf_counter()
    args = ["-q", "--tb=short", "tests", "standalone5a", "selective5b", "corrected_stage4", "pr47_validation"]
    if suite == "notebook":
        args = args[:2] + ["tests/notebooks"]  # contracts live in the default suite, no notebook marks
    elif suite == "realdata":
        args += ["-m", "realdata", *("--deselect=" + name for name in REFITS)]
    elif suite != "default":
        args += ["-m", suite]
    status = pytest.main(args, plugins=[report])
    counts = Counter(value for outcomes in report.nodes.values() for value in outcomes)
    result = dict(exit=int(status), seconds=perf_counter() - start, counts=counts, warnings=report.warnings,
                  nodes=report.nodes)
    (folder / (suite + ".json")).write_text(json.dumps(result, indent=2), encoding="utf8")
    return status


def summary(folder):
    from upstream_regeneration.records import environment
    membership = defaultdict(list)
    results = {}
    for suite in SUITES:
        file = folder / (suite + ".json")
        if file.exists():
            results[suite] = json.loads(file.read_text(encoding="utf8"))
            for node in results[suite].pop("nodes"):
                membership[node].append(suite)
    overlap = {k: names for k, names in membership.items() if len(names) > 1}
    body = dict(historical_refits_not_run=REFITS, environment=environment(), suites=results, distinct=len(membership), overlap=overlap,
                executions=sum(map(len, membership.values())), missing=sorted(set(SUITES) - results.keys()))
    (folder / "tests.json").write_text(json.dumps(body, indent=2), encoding="utf8")
    print(json.dumps({**body, "overlap": len(overlap)}))
    return int(bool(body["missing"] or any(x["exit"] for x in results.values())))


if __name__ == "__main__":
    out, mode = Path(sys.argv[1]), sys.argv[2]
    sys.exit(summary(out) if mode == "summary" else run(out, mode))
