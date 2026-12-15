"""Read-only reconciliation to the executed trees. Never a resume identity."""
import json

from upstream_regeneration import records as tree
from feature_research import research_records as records
from corrected_stage4 import step4a as a, step4b as b

# Only these tests changed under code_files(). Check both ends of each substitution.
TESTS = {
    "tests/realdata/test_pr42_stage3_simplification.py": (
        "89d59526181377c2dca6b209a07292a9a4642e566b2677c454ba7eb097355eb7",
        "b310ef31897dedbc25fe90e0d6b1f0cefb5d2bfcaf4293d9f7e4e407b1476b26"),
    "tests/corrected_cascade/test_glass_continuation.py": (
        "43133843743ce1847254d297ae101e9c0d1101f415371dd312cd1fbb4b5e3746",
        "156b28be0fcaadc7fd5434fc02cce68aee84032901eca4988e11457c935f9665"),
    "tests/feature_research/test_pr46_figures.py": (
        "79b9fdf9cb5df5c238249a762869ff5dd9adb0f4fa52a45e84b7a1f2eb97f857",
        "d8fd3a41ed4cbd34783485fb49ece91c9093740b4220c7fe2547a4ed3c4abe9e"),
}


def restored():
    for path, (_, current) in TESTS.items():
        a.require(tree.file_sha256_lf(tree.BANK_ROOT / path) == current, path)
    old = {path: before for path, (before, _) in TESTS.items()}
    restored_tree = tree.code_identity(overrides=old)
    a.require(restored_tree["code_sha256"] == "9e9291b67049e0f7e635868e3984ecae0d427d21b6c0f7126919d83fc8054195"
              and restored_tree["files"] == 595, "Commit 5 code tree")
    return old


def registration(file, pin):
    reg = json.loads((b.ROOT / file).read_text(encoding="utf8"))
    a.require(records.content_digest({"registration": reg}) == pin, file)
    for path, digest in reg["files"].items():
        a.require(tree.file_sha256_lf(tree.BANK_ROOT / path) == digest, path)
    return reg
