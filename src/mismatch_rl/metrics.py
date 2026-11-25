"""Per-token mismatch between rollout log-probs and trainer log-probs.

Definitions (DECISIONS.md D-009). For every response token where the mask is on:

    log_ratio = trainer_logp - rollout_logp
    is_ratio  = exp(log_ratio)            # trainer probability / rollout probability

`rollout_logp` is what the rollout engine (vLLM) reported for the token it sampled;
`trainer_logp` is the trainer's (FSDP actor's) log-prob of that same token.

All arithmetic is float64: at gaps of ~1e-2 the k3 term exp(x) - x - 1 is ~5e-5, and for
smaller gaps it falls below what float32 can resolve next to exp(x) ~ 1.

This module depends on torch only, so it can be tested without verl or a GPU.
"""

from __future__ import annotations

import math

import torch

# (name, first position, one past the last position); positions are 0-based indices into
# the response. None means no upper limit.
POSITION_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("pos_0_128", 0, 128),
    ("pos_128_512", 128, 512),
    ("pos_512_plus", 512, None),
)

LOG_RATIO_THRESHOLD = 0.1

# Statistics reported for all tokens and again for each position bucket.
STAT_NAMES: tuple[str, ...] = (
    "n_tokens",
    "abs_log_ratio_mean",
    "abs_log_ratio_p99",
    "log_ratio_mean",
    "k3_kl",
    "is_ratio_max",
    "is_ratio_p99",
    "frac_abs_log_ratio_gt_0p1",
)

# Histogram bin edges for per-token log ratios: one central bin (-1e-6, 1e-6), then ten
# bins per decade out to |log ratio| = 10 on each side, plus one overflow bin per side.
_DECADE_EDGES = [10.0 ** (-6 + k / 10) for k in range(71)]
HIST_EDGES: tuple[float, ...] = tuple([-e for e in reversed(_DECADE_EDGES)] + _DECADE_EDGES)


def token_log_ratios(
    rollout_logp: torch.Tensor, trainer_logp: torch.Tensor, response_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Select the valid response tokens.

    Args:
        rollout_logp, trainer_logp: (batch, response_len) log-probs of the sampled tokens.
        response_mask: (batch, response_len); non-zero where the token is a real response token.

    Returns:
        log_ratio: 1-D float64, trainer_logp - rollout_logp for each valid token.
        position: 1-D int64, the token's 0-based index within its response.
        n_nonfinite: valid (masked-in) tokens dropped because either log-prob was nan or inf.
    """
    if not (rollout_logp.shape == trainer_logp.shape == response_mask.shape):
        raise ValueError(
            f"shape mismatch: rollout {tuple(rollout_logp.shape)}, trainer {tuple(trainer_logp.shape)}, "
            f"mask {tuple(response_mask.shape)}"
        )
    if rollout_logp.dim() != 2:
        raise ValueError(f"expected (batch, response_len) tensors, got {rollout_logp.dim()} dimensions")

    mask = response_mask != 0
    log_ratio = trainer_logp.detach().to(torch.float64) - rollout_logp.detach().to(torch.float64)
    finite = torch.isfinite(log_ratio)
    keep = mask & finite
    n_nonfinite = int((mask & ~finite).sum())
    position = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    return log_ratio[keep], position[keep], n_nonfinite


def quantile(sorted_values: torch.Tensor, q: float) -> float:
    """Quantile of an ascending 1-D tensor with linear interpolation (numpy's default)."""
    n = sorted_values.numel()
    if n == 0:
        return math.nan
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def summarize(log_ratio: torch.Tensor) -> dict[str, float]:
    """The statistics in STAT_NAMES for a 1-D float64 tensor of per-token log ratios."""
    n = log_ratio.numel()
    if n == 0:
        stats = {name: math.nan for name in STAT_NAMES}
        stats["n_tokens"] = 0
        return stats

    ascending = torch.sort(log_ratio).values
    abs_ascending = torch.sort(log_ratio.abs()).values
    # k3 estimator of KL(rollout || trainer): E_rollout[r - 1 - log r], r = trainer / rollout.
    # expm1 keeps precision when the log ratio is tiny.
    k3 = torch.expm1(log_ratio) - log_ratio
    return {
        "n_tokens": n,
        "abs_log_ratio_mean": float(abs_ascending.mean()),
        "abs_log_ratio_p99": quantile(abs_ascending, 0.99),
        "log_ratio_mean": float(log_ratio.mean()),
        "k3_kl": float(k3.mean()),
        "is_ratio_max": float(torch.exp(ascending[-1])),
        "is_ratio_p99": quantile(torch.exp(ascending), 0.99),
        "frac_abs_log_ratio_gt_0p1": float((abs_ascending > LOG_RATIO_THRESHOLD).double().mean()),
    }


def bucket_mask(position: torch.Tensor, start: int, stop: int | None) -> torch.Tensor:
    keep = position >= start
    if stop is not None:
        keep &= position < stop
    return keep


def compute_mismatch_metrics(
    rollout_logp: torch.Tensor,
    trainer_logp: torch.Tensor,
    response_mask: torch.Tensor,
    prefix: str = "mismatch",
) -> dict[str, float]:
    """All mismatch metrics for one training step, as a flat dict of floats.

    Keys are `<prefix>/<stat>` for all tokens and `<prefix>/<bucket>/<stat>` for each
    position bucket, plus `<prefix>/n_nonfinite`. A bucket with no tokens reports
    n_tokens = 0 and nan for everything else.
    """
    log_ratio, position, n_nonfinite = token_log_ratios(rollout_logp, trainer_logp, response_mask)
    metrics = {f"{prefix}/{name}": value for name, value in summarize(log_ratio).items()}
    metrics[f"{prefix}/n_nonfinite"] = n_nonfinite
    for bucket, start, stop in POSITION_BUCKETS:
        stats = summarize(log_ratio[bucket_mask(position, start, stop)])
        metrics.update({f"{prefix}/{bucket}/{name}": value for name, value in stats.items()})
    return metrics


def metric_keys(prefix: str = "mismatch") -> list[str]:
    """Every key compute_mismatch_metrics returns, in order."""
    keys = [f"{prefix}/{name}" for name in STAT_NAMES] + [f"{prefix}/n_nonfinite"]
    for bucket, _, _ in POSITION_BUCKETS:
        keys += [f"{prefix}/{bucket}/{name}" for name in STAT_NAMES]
    return keys


def log_ratio_histogram(log_ratio: torch.Tensor, position: torch.Tensor) -> list[dict]:
    """Histogram of per-token log ratios over HIST_EDGES, for all tokens and per bucket.

    Returns one row per (bucket, bin): {"bucket", "bin_lo", "bin_hi", "count"}. A bin holds
    bin_lo <= x < bin_hi; the first and last bins are open-ended (-inf / +inf).
    """
    edges = torch.tensor(HIST_EDGES, dtype=torch.float64, device=log_ratio.device)
    lows = [-math.inf, *HIST_EDGES]
    highs = [*HIST_EDGES, math.inf]
    selections = [("all", torch.ones_like(position, dtype=torch.bool))]
    selections += [(bucket, bucket_mask(position, start, stop)) for bucket, start, stop in POSITION_BUCKETS]

    rows = []
    for bucket, keep in selections:
        index = torch.bucketize(log_ratio[keep], edges, right=True)
        counts = torch.bincount(index, minlength=len(lows)).tolist()
        rows += [
            {"bucket": bucket, "bin_lo": lo, "bin_hi": hi, "count": int(c)}
            for lo, hi, c in zip(lows, highs, counts, strict=True)
        ]
    return rows
