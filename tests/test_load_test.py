import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "load_test", Path(__file__).resolve().parent.parent / "scripts" / "load_test.py"
)
load_test = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(load_test)


def test_percentile_uses_nearest_rank():
    values = [float(i) for i in range(1, 21)]

    assert load_test.percentile(values, 0.95) == 19.0
    assert load_test.percentile(values, 0.5) == 10.0
    assert load_test.percentile([1.0], 0.95) == 1.0
