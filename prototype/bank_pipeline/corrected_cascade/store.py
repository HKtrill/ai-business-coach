"""
corrected_cascade.store
=======================
PR 47 Commit 3, Step 3A: the node store of a graph run. Receipts are
write-once research records (``feature_research.research_records``: canonical
content digest, ``.sha256`` sidecar, the run's code and environment identity);
outputs are Git-ignored files beside them, bound by SHA-256.

Layout of ``<root>/<run_id>/``::

    plan.json                       the run plan record: graph, every contract digest, settings,
                                    population, lanes and limits (written once, first)
    node_<slug>.json                one receipt per completed node or request (written once, last)
    nodes/<slug>/contract.json      the node's execution contract, written at its first attempt
    nodes/<slug>/attempt_<n>.json   attempt n started (pid, worker, time)
    nodes/<slug>/attempt_<n>.failed.json   attempt n failed (cause, error, evidence)
    nodes/<slug>/outputs/           the completed attempt's outputs, renamed into place
    nodes/<slug>/tmp_<n>/           outputs attempt n was writing when it stopped (kept, never read)
    nodes/<slug>/partial_<n>/       outputs of attempt n that never got a receipt (kept, never read)

Status of a node (``status``)
    completed    the receipt authenticates, its contract digest is the expected one and every
                 output file matches its recorded SHA-256 and size (nothing else is accepted)
    failed       the latest attempt wrote a failure record (no receipt)
    interrupted  an attempt started and left neither receipt nor failure record, or outputs
                 exist without a receipt; partial outputs are never a cache entry
    absent       never started

Anything else raises ``StateError`` and is never rebuilt under the same identity: a receipt or
contract that differs from the expected contract (stale), a receipt that fails its sidecar or
content digest, or an output that is missing, extra or altered (corrupted).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

PLAN = "plan"
OBJECT, ARRAYS = "joblib", "npz"


class StateError(RuntimeError):
    """Stored state is stale, incomplete or corrupted: it is rejected, never silently rebuilt."""


def slug(name: str) -> str:
    """A record-safe name for a node or request (``pair_0_1.glass.score_b1`` -> ``pair_0_1__glass__score_b1``)."""
    out = name.replace(".", "__")
    if not out.replace("_", "").isalnum() or out.lower() != out:
        raise StateError(f"invalid node name {name!r}")
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_once(path: Path, body: Mapping[str, Any]) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(body, fh, indent=1, sort_keys=True, default=str)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())


def array_digest(a: np.ndarray) -> str:
    """Content digest of an array (dtype, shape, bytes): the stream identity of an output."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


class NodeStore:
    """The node store of one run (``root/run_id``); see the module docstring."""

    def __init__(self, root: Path, run_id: str):
        from feature_research.research_records import check_run_id
        self.root = Path(root)
        self.run_id = check_run_id(run_id)
        self.folder = self.root / self.run_id
        self._run = None

    # -- the run handle (write-once research records) ----------------------------------------------
    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()) -> Path:
        """Create the run with its plan record (the folder must not exist)."""
        from feature_research import research_records as records
        self._run = records.start_run(commit=3, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook="corrected_cascade (Step 3B graph run)", code_files=tuple(code_files))
        return records.write_run_record(self._run, PLAN, dict(plan))

    def reopen(self, *, check_environment: bool = True):
        """
        The run handle of an existing run, from its plan record (the PR 46 ``reopen`` pattern):
        this session's code and environment must be the recorded ones.
        """
        from feature_research import research_records as records
        from upstream_regeneration.records import environment
        saved = records.read_run_record(self.run_id, PLAN, root=self.root)
        code = records.code_identity(code_files=tuple(saved["code"]["files_sha256_lf"]))
        if code != saved["code"]:
            raise StateError("code differs from the run being resumed: start a new run")
        if check_environment and environment() != saved["environment"]:
            raise StateError("environment differs from the run being resumed: start a new run")
        r = saved["run"]
        written = sorted(p.name[:-5] for p in self.folder.glob("*.json"))
        self._run = records.Run(run_id=self.run_id, commit=r["commit"], notebook=r["notebook"], seeds=saved["seeds"],
                                started_utc=r["started_utc"], code=saved["code"], environment=saved["environment"],
                                root=self.root, written=written)
        return saved

    def plan(self) -> Dict[str, Any]:
        from feature_research import research_records as records
        return records.read_run_record(self.run_id, PLAN, root=self.root)

    # -- paths ---------------------------------------------------------------------------------------
    def node_dir(self, name: str) -> Path:
        return self.folder / "nodes" / slug(name)

    def receipt_path(self, name: str) -> Path:
        return self.folder / f"node_{slug(name)}.json"

    def _attempts(self, name: str) -> List[int]:
        d = self.node_dir(name)
        return sorted(int(p.name[len("attempt_"):-len(".json")]) for p in d.glob("attempt_*.json")
                      if not p.name.endswith(".failed.json")) if d.is_dir() else []

    # -- status ----------------------------------------------------------------------------------------
    def stored_contract(self, name: str) -> Optional[Dict[str, Any]]:
        """The contract file of a started node, authenticated by its own digest (None if never started)."""
        from feature_research.research_records import content_digest
        p = self.node_dir(name) / "contract.json"
        if not p.is_file():
            return None
        try:
            stored = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            raise StateError(f"{name}: unreadable contract file (corrupted)") from None
        if stored.get("node") != name or content_digest({"contract": stored.get("contract")}) != stored.get("digest"):
            raise StateError(f"{name}: contract file does not match its digest (corrupted)")
        return stored

    def status(self, name: str, digest: str) -> Tuple[str, Dict[str, Any]]:
        """``(status, detail)`` against the expected contract digest; raises ``StateError`` for
        stale, corrupted or unreadable state."""
        d = self.node_dir(name)
        receipt = self.receipt_path(name)
        stored = self.stored_contract(name)
        if stored is not None and stored["digest"] != digest:
            raise StateError(f"{name}: stored contract differs from the expected contract (stale state)")
        if receipt.is_file():
            return "completed", self.verify(name, digest)
        attempts = self._attempts(name)
        if not attempts:
            return ("interrupted", {"reason": "outputs without a receipt"}) if (d / "outputs").exists() \
                else ("absent", {})
        last = attempts[-1]
        failed = d / f"attempt_{last}.failed.json"
        if failed.is_file():
            return "failed", json.loads(failed.read_text(encoding="utf-8"))
        return "interrupted", {"attempt": last}

    def verify(self, name: str, digest: str) -> Dict[str, Any]:
        """The receipt of a completed node, after every check of a cache hit."""
        from feature_research import research_records as records
        try:
            rec = records.read_run_record(self.run_id, f"node_{slug(name)}", root=self.root)
        except Exception as exc:                             # sidecar or content digest
            raise StateError(f"{name}: receipt does not authenticate: {exc}") from None
        if rec.get("contract_sha256") != digest or rec.get("node") != name:
            raise StateError(f"{name}: receipt was written for another contract (stale state)")
        out = self.node_dir(name) / "outputs"
        recorded = rec.get("outputs", {})
        present = sorted(p.name for p in out.iterdir()) if out.is_dir() else []
        if present != sorted(v["file"] for v in recorded.values()):
            raise StateError(f"{name}: outputs {present} are not the recorded outputs (corrupted)")
        for key, v in recorded.items():
            p = out / v["file"]
            if p.stat().st_size != v["bytes"] or _sha256_file(p) != v["sha256"]:
                raise StateError(f"{name}: output {key} does not match its recorded SHA-256 (corrupted)")
        return rec

    # -- attempts ----------------------------------------------------------------------------------------
    def begin(self, name: str, contract: Mapping[str, Any], digest: str, *, worker: str) -> int:
        """Record a new attempt; the contract file is written at the first one and must match later."""
        from feature_research.research_records import _now
        from feature_research.research_records import content_digest
        if content_digest({"contract": json.loads(json.dumps(contract, default=str))}) != digest:
            raise StateError(f"{name}: the contract does not have the planned digest")
        d = self.node_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        stored = self.stored_contract(name)
        if stored is not None:
            if stored["digest"] != digest:
                raise StateError(f"{name}: a different contract was started here (stale state)")
        else:
            _write_json_once(d / "contract.json", {"node": name, "digest": digest, "contract": contract})
        if self.receipt_path(name).exists():
            raise StateError(f"{name}: already completed; a completed node is never re-executed")
        out = d / "outputs"
        attempts = self._attempts(name)
        n = (attempts[-1] + 1) if attempts else 1
        if out.exists():                                    # an interrupted attempt's outputs: kept, set aside
            out.rename(d / f"partial_{n - 1 if attempts else 0}")
        _write_json_once(d / f"attempt_{n}.json", {"node": name, "attempt": n, "pid": os.getpid(), "worker": worker,
                                                   "started_utc": _now(), "contract_sha256": digest})
        return n

    def fail(self, name: str, attempt: int, *, cause: str, error: str, record: Optional[Mapping] = None) -> None:
        from feature_research.research_records import _now
        p = self.node_dir(name) / f"attempt_{attempt}.failed.json"
        if not p.exists():
            _write_json_once(p, {"node": name, "attempt": attempt, "cause": cause, "error": error,
                                 "failed_utc": _now(), "record": dict(record or {})})

    def complete(self, name: str, attempt: int, digest: str, *, objects: Mapping[str, Any],
                 arrays: Mapping[str, np.ndarray], record: Mapping[str, Any]) -> Dict[str, Any]:
        """
        Write the outputs into a temporary folder, move it into place, then write the receipt
        (exclusive). A crash before the receipt leaves an interrupted attempt, never a cache entry.
        """
        import joblib
        from feature_research import research_records as records
        if self._run is None:
            raise StateError("reopen the run (authenticated) before completing a node")
        d = self.node_dir(name)
        tmp = d / f"tmp_{attempt}"
        tmp.mkdir(exist_ok=False)
        files: Dict[str, Dict[str, Any]] = {}
        for key, obj in objects.items():
            p = tmp / f"{key}.{OBJECT}"
            joblib.dump(obj, p, compress=3)
            files[key] = {"file": p.name}
        if arrays:
            p = tmp / f"streams.{ARRAYS}"
            with open(p, "xb") as fh:
                np.savez_compressed(fh, **{k: np.asarray(v) for k, v in arrays.items()})
            files["streams"] = {"file": p.name}
        for v in files.values():
            p = tmp / v["file"]
            with open(p, "rb+") as fh:
                os.fsync(fh.fileno())
            v.update(sha256=_sha256_file(p), bytes=p.stat().st_size)
        os.replace(tmp, d / "outputs")
        streams = {k: {"sha256": array_digest(np.asarray(v)), "shape": list(np.shape(v)), "dtype": np.asarray(v).dtype.str}
                   for k, v in arrays.items()}
        body = {"node": name, "contract_sha256": digest, "attempt": attempt, "outputs": files, "streams": streams,
                "record": dict(record)}
        records.write_run_record(self._run, f"node_{slug(name)}", body)
        return body

    # -- reading outputs -------------------------------------------------------------------------------
    def load_object(self, name: str, key: str, digest: str):
        """A verified output object of a completed node (digest checked before unpickling)."""
        import joblib
        rec = self.verify(name, digest)
        return joblib.load(self.node_dir(name) / "outputs" / rec["outputs"][key]["file"])

    def load_arrays(self, name: str, digest: str) -> Dict[str, np.ndarray]:
        rec = self.verify(name, digest)
        with np.load(self.node_dir(name) / "outputs" / rec["outputs"]["streams"]["file"], allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        if {k: array_digest(v) for k, v in arrays.items()} != {k: v["sha256"] for k, v in rec["streams"].items()}:
            raise StateError(f"{name}: streams do not match their recorded digests (corrupted)")
        return arrays

    def remove_run(self) -> None:          # tests only
        shutil.rmtree(self.folder)
