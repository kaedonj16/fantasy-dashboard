"""Guard: every _run_step name in cron_daily.py is registered in CRON_STEPS.

CRON_STEPS doubles as the CRON_ONLY validator list: main() runs NOTHING
when CRON_ONLY names a step missing from the tuple. On 2026-11-30 a manual
CRON_ONLY=build_daily_advanced_metrics run (to populate the new Weighted
Target Share snapshot) silently ran nothing because that step, and 23
others, were never registered. This parses the source only (importing
cron_daily executes module-level work), so a future step added to main()
without a registry entry fails here instead of during a live rescue run.
"""
import ast
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CRON_DAILY = os.path.join(_ROOT, "cron_daily.py")


def _parse():
    return ast.parse(open(_CRON_DAILY, encoding="utf-8").read())


def _cron_steps(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "CRON_STEPS" for t in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise AssertionError("CRON_STEPS assignment not found in cron_daily.py")


def _run_step_names(tree):
    names = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_run_step"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            names.add(node.args[1].value)
    return names


def test_every_run_step_name_is_registered():
    tree = _parse()
    registered = set(_cron_steps(tree))
    missing = sorted(_run_step_names(tree) - registered)
    assert not missing, (
        f"_run_step names missing from CRON_STEPS (CRON_ONLY could never "
        f"run them solo): {missing}"
    )


def test_build_daily_advanced_metrics_is_registered():
    # The 2026-11-30 live incident: this exact name was rejected by the
    # CRON_ONLY gate, so the advanced-metrics snapshot could not be run solo.
    assert "build_daily_advanced_metrics" in _cron_steps(_parse())


def test_cron_steps_has_no_duplicates():
    steps = _cron_steps(_parse())
    assert len(steps) == len(set(steps)), "duplicate entries in CRON_STEPS"
