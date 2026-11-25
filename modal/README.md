# modal/

Modal launch code lives here. Modal is for multi-GPU runs and FP8 (C3) only, and never
without `scripts/modal_budget.py` approving the cost first (see CLAUDE.md).

Do not add an `__init__.py` to this directory: it would shadow the installed `modal`
package whenever the repo root is on `sys.path`. `tests/test_env.py` checks for this.
