# Repair CI test imports

The latest Windows Actions failures occur during pytest collection, before wheel
verification. Tests import helpers through the repository's `scripts` namespace,
but the console `pytest` entry point does not automatically put the working directory
on Python's import path. Local `python -m pytest` runs do, masking the difference.

The epoch-5,856 run fails on `tests/test_policy_refinement.py` with
`ModuleNotFoundError: No module named 'scripts'`:
[failed run](https://github.com/souuk/f1fruitfly/actions/runs/39913360911).
The later curriculum run has the same error in three test modules:
[failed run](https://github.com/souuk/f1fruitfly/actions/runs/39922513963).
Launching `.venv/Scripts/pytest.exe --collect-only` locally reproduces all three errors.

Add `pythonpath = ["."]` to pytest's checked-in configuration so the console and
module entry points resolve repository script helpers consistently. This is test-only
configuration; it does not add `src` to the runtime path or change the isolated
installed-wheel checks. Keep the workflow's actual console entry point as the local
validation command in `AGENTS.md`.

Afterward the exact console entry point passes **392 tests**, with one full-source
integration test deselected, in **25.15 s** locally. Ruff lint/format and whitespace
checks pass. The separate correction-archive asset guard was already repaired in the
encoder investigation; it now executes rather than being hidden by collection failure.
No dependency versions, neural weights, training state or workflow permissions change.

GitHub verification: [run 39923400627](https://github.com/souuk/f1fruitfly/actions/runs/39923400627)
passes on the hosted Windows runner, including locked dependencies, style, the full
non-integration suite, wheel installation and every installed-package playback/evaluation check.
