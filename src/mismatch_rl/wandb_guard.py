"""Keep a wandb failure from stopping a run (DECISIONS.md D-015).

verl calls `wandb.init`, `wandb.log` and `wandb.finish` as attributes of the wandb module.
`install()` replaces those three with versions that never raise:

  * init: if it fails (bad key, no network, timeout), try again offline; the run is then
    written to disk and can be uploaded later with scripts/wandb_sync.py. If offline also
    fails, wandb is disabled for the run.
  * log, finish: an error is reported once (and every 100th time after) and swallowed.

The local metrics.jsonl is the source of truth, so losing wandb loses nothing.
Only exception class names are printed, never messages or environment values.
"""

from __future__ import annotations

import os
import sys

_FLAG = "_mismatch_rl_guarded"


def _say(message: str) -> None:
    print(f"[wandb-guard] {message}", file=sys.stderr, flush=True)


def install(wandb_module=None):
    """Wrap init/log/finish on the wandb module (or a stand-in, for tests). Idempotent."""
    if wandb_module is None:
        import wandb as wandb_module
    if getattr(wandb_module, _FLAG, False):
        return wandb_module

    real_init, real_log, real_finish = wandb_module.init, wandb_module.log, wandb_module.finish
    failures = {"log": 0}

    def init(*args, **kwargs):
        for mode in (None, "offline", "disabled"):
            if mode is not None:
                os.environ["WANDB_MODE"] = mode
                kwargs["mode"] = mode
            try:
                run = real_init(*args, **kwargs)
            except Exception as e:  # noqa: BLE001 - nothing wandb raises may stop training
                _say(f"wandb.init failed in mode {mode or os.environ.get('WANDB_MODE', 'online')!r} ({type(e).__name__})")
                continue
            if mode is not None:
                _say(f"continuing with wandb {mode}; local metrics.jsonl is unaffected")
            return run
        _say("continuing without wandb")
        return None

    def log(*args, **kwargs):
        try:
            return real_log(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            failures["log"] += 1
            if failures["log"] == 1 or failures["log"] % 100 == 0:
                _say(f"wandb.log failed ({type(e).__name__}), {failures['log']} time(s) so far; training continues")
            return None

    def finish(*args, **kwargs):
        try:
            return real_finish(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            _say(f"wandb.finish failed ({type(e).__name__}); ignored")
            return None

    wandb_module.init, wandb_module.log, wandb_module.finish = init, log, finish
    setattr(wandb_module, _FLAG, True)
    return wandb_module
