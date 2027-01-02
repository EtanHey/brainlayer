"""Run both flat suites against the wheel, keeping pytest out of the import gate's venv."""

import argparse
import sys
import sysconfig
from pathlib import Path

CASES = {
    "tests/test_flat_binary_search.py": "test_mixed_distances_and_visibility",
    "tests/test_flat_binary_refresh.py": "test_a_thousand_questions_over_a_random_history_match_sqlite_vec",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_deps", type=Path)
    parser.add_argument("--corrupt-counts", action="store_true", help="negative control only, expect parity failures")
    args = parser.parse_args()
    # -I excludes the checkout and PYTHONPATH. Only add the test tools and the root
    # for tests.test_hybrid_search and scripts.check_stray_apps. Disable pytest's src entry.
    sys.path[:0] = [str(args.test_deps.resolve()), str(Path(__file__).resolve().parents[2])]
    import numpy as np
    import pytest

    if np.__version__.split(".")[0] != "2" or not isinstance(np.bitwise_count, np.ufunc):
        raise SystemExit(f"Expected NumPy 2 with bitwise_count, got {np.__version__}")
    real_count = np.bitwise_count
    native = {f"{path}::{name}[False]" for path, name in CASES.items()}
    required = native | {f"{path}::{name}[True]" for path, name in CASES.items()}
    passed = set()
    observed = set()

    class WheelChecks:
        def pytest_collection_finish(self, session):
            from brainlayer import flat_binary

            required.update(item.nodeid for item in session.items)
            print(f"NumPy {np.__version__}, installed scan {flat_binary.__file__}")

        @pytest.fixture(autouse=True)
        def watch_count(self, request, monkeypatch):
            node = request.node.nodeid
            if node not in native:
                return
            from brainlayer import flat_binary

            def count(words, **kwargs):
                result = real_count(words, **kwargs)
                if words.size and sys._getframe(1).f_code is flat_binary._hamming.__code__:
                    observed.add(node)
                    if args.corrupt_counts:
                        result.fill(0)
                return result

            monkeypatch.setattr(np, "bitwise_count", count)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
                passed.add(report.nodeid)

    code = pytest.main(["-v", "-o", "pythonpath=", *CASES], plugins=[WheelChecks()])
    if code:
        return code
    site = Path(sysconfig.get_path("purelib")).resolve()
    for name, module in tuple(sys.modules.items()):
        if name == "brainlayer" or name.startswith("brainlayer."):
            origin = getattr(module, "__file__", None)
            if module is not None and (not origin or not Path(origin).resolve().is_relative_to(site)):
                raise SystemExit(f"{name} did not come from the installed wheel")
    missing = (required - passed) | (native - observed)
    if missing:
        raise SystemExit(f"Missing parity pass or real bitwise_count call: {sorted(missing)}")
    print("Observed NumPy 2 bitwise_count in", *sorted(observed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
