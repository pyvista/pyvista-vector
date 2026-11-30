"""
No exception may cross the C ABI.

``extern "C"`` says nothing about C++ stack unwinding, so every entry point is a
function-try-block whose handler returns that function's error status or empty
value. Two constant/switch helpers that cannot allocate or throw are exempt.
"""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "cpp" / "include" / "pvvec" / "pvvec.h"
SOURCES = sorted((ROOT / "cpp" / "src").glob("*.cpp"))

CANNOT_THROW = {
    "pvvec_abi_version": "returns a preprocessor constant",
    "pvvec_status_message": "returns a string literal from a switch over an int",
}


def _declared() -> list[str]:
    return sorted(set(re.findall(r"PVVEC_API\s+[\w *]+?\b(pvvec_\w+)\s*\(", HEADER.read_text())))


def _definition(name: str) -> tuple[Path, bool] | None:
    pattern = re.compile(rf"^[\w *]*\b{re.escape(name)}\s*\([^)]*\)\s*(try)?\s*\{{", re.MULTILINE | re.DOTALL)
    for source in SOURCES:
        found = pattern.search(source.read_text())
        if found:
            return source, bool(found.group(1))
    return None


def test_every_entry_point_is_defined() -> None:
    """Every declared PVVEC_API symbol has a C++ definition."""
    assert HEADER.exists(), f"header not found at {HEADER}"
    declared = _declared()
    assert declared, "found no PVVEC_API declarations"
    missing = [name for name in declared if _definition(name) is None]
    assert not missing, f"declared in pvvec.h but not defined in cpp/src: {missing}"


def test_no_exception_can_leave_the_c_abi() -> None:
    """Every throwing-capable C ABI entry point is a function-try-block."""
    unguarded = []
    for name in _declared():
        located = _definition(name)
        assert located is not None
        source, guarded = located
        if not guarded and name not in CANNOT_THROW:
            unguarded.append(f"{name} ({source.relative_to(ROOT)})")

    assert not unguarded, f"entry points missing function-try-block guards: {', '.join(unguarded)}"


def test_the_exemptions_still_exist() -> None:
    """Stale exemptions must not linger when symbols change."""
    declared = set(_declared())
    stale = sorted(set(CANNOT_THROW) - declared)
    assert not stale, f"CANNOT_THROW names missing entry points: {stale}"
