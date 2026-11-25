"""Synthetic tensors with known answers for src/mismatch_rl/metrics.py."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from mismatch_rl import metrics as M  # noqa: E402


def rollout(batch=4, length=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return -torch.rand(batch, length, generator=g, dtype=torch.float64) * 5.0


def test_identical_logprobs_give_all_zeros():
    r = rollout()
    m = M.compute_mismatch_metrics(r, r.clone(), torch.ones_like(r))
    assert m["mismatch/n_tokens"] == r.numel()
    assert m["mismatch/n_nonfinite"] == 0
    for name in ("abs_log_ratio_mean", "abs_log_ratio_p99", "log_ratio_mean", "k3_kl", "frac_abs_log_ratio_gt_0p1"):
        assert m[f"mismatch/{name}"] == 0.0, name
    assert m["mismatch/is_ratio_max"] == 1.0
    assert m["mismatch/is_ratio_p99"] == 1.0


@pytest.mark.parametrize("offset", [0.2, -0.05, 1e-3])
def test_fixed_offset_gives_known_kl(offset):
    r = rollout()
    m = M.compute_mismatch_metrics(r, r + offset, torch.ones_like(r))
    assert m["mismatch/abs_log_ratio_mean"] == pytest.approx(abs(offset), rel=1e-12)
    assert m["mismatch/abs_log_ratio_p99"] == pytest.approx(abs(offset), rel=1e-12)
    assert m["mismatch/log_ratio_mean"] == pytest.approx(offset, rel=1e-12)
    # k3 = exp(x) - x - 1 for a constant x
    assert m["mismatch/k3_kl"] == pytest.approx(math.expm1(offset) - offset, rel=1e-9)
    assert m["mismatch/is_ratio_max"] == pytest.approx(math.exp(offset), rel=1e-12)
    assert m["mismatch/is_ratio_p99"] == pytest.approx(math.exp(offset), rel=1e-12)
    assert m["mismatch/frac_abs_log_ratio_gt_0p1"] == (1.0 if abs(offset) > 0.1 else 0.0)


def test_k3_keeps_precision_for_float32_inputs_with_tiny_gaps():
    # A naive float32 exp(x) - x - 1 is pure rounding noise at this size.
    r = rollout().to(torch.float32)
    t = r + 1e-4
    realised = t.double().numpy() - r.double().numpy()  # what float32 actually stored
    expected = float(np.mean(np.expm1(realised) - realised))
    m = M.compute_mismatch_metrics(r, t, torch.ones_like(r))
    assert expected == pytest.approx(5e-9, rel=0.05)
    assert m["mismatch/k3_kl"] == pytest.approx(expected, rel=1e-9)


def test_quantiles_match_numpy():
    g = torch.Generator().manual_seed(1)
    r = rollout(batch=8, length=200)
    noise = torch.randn(r.shape, generator=g, dtype=torch.float64) * 0.05
    m = M.compute_mismatch_metrics(r, r + noise, torch.ones_like(r))
    flat = noise.numpy().ravel()
    assert m["mismatch/abs_log_ratio_p99"] == pytest.approx(np.percentile(np.abs(flat), 99), rel=1e-12)
    assert m["mismatch/is_ratio_p99"] == pytest.approx(np.percentile(np.exp(flat), 99), rel=1e-12)
    assert m["mismatch/is_ratio_max"] == pytest.approx(np.exp(flat.max()), rel=1e-12)
    assert m["mismatch/abs_log_ratio_mean"] == pytest.approx(np.abs(flat).mean(), rel=1e-12)
    assert m["mismatch/k3_kl"] == pytest.approx(np.mean(np.expm1(flat) - flat), rel=1e-12)
    assert m["mismatch/frac_abs_log_ratio_gt_0p1"] == pytest.approx(np.mean(np.abs(flat) > 0.1), rel=1e-12)


def test_known_p99_on_a_ramp():
    # |log ratio| = 0, 0.01, ..., 1.00 (101 values): the 99th percentile is exactly 0.99.
    ramp = torch.arange(101, dtype=torch.float64).unsqueeze(0) / 100
    r = torch.zeros_like(ramp) - 1.0
    m = M.compute_mismatch_metrics(r, r + ramp, torch.ones_like(r))
    assert m["mismatch/abs_log_ratio_p99"] == pytest.approx(0.99, rel=1e-12)
    assert m["mismatch/frac_abs_log_ratio_gt_0p1"] == pytest.approx(90 / 101, rel=1e-12)


def test_masked_tokens_are_ignored():
    r = rollout(batch=3, length=10)
    t = r + 0.02
    mask = torch.zeros_like(r)
    mask[0, :10] = 1
    mask[1, :4] = 1  # ragged: row 2 fully masked out
    # Garbage where the mask is off must not leak in.
    t[1, 4:] = 1e6
    t[2, :] = float("nan")
    r[2, 0] = float("-inf")
    m = M.compute_mismatch_metrics(r, t, mask)
    assert m["mismatch/n_tokens"] == 14
    assert m["mismatch/n_nonfinite"] == 0
    assert m["mismatch/abs_log_ratio_mean"] == pytest.approx(0.02, rel=1e-9)
    assert m["mismatch/is_ratio_max"] == pytest.approx(math.exp(0.02), rel=1e-9)
    assert m["mismatch/frac_abs_log_ratio_gt_0p1"] == 0.0


def test_mask_dtypes_are_equivalent():
    r = rollout(batch=2, length=8)
    t = r + torch.linspace(0, 0.3, 8, dtype=torch.float64)
    base = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0]])
    results = [M.compute_mismatch_metrics(r, t, base.to(dt)) for dt in (torch.bool, torch.int64, torch.float32)]
    assert results[0] == results[1] == results[2]
    assert results[0]["mismatch/n_tokens"] == 9


def test_nonfinite_valid_tokens_are_counted_and_dropped():
    r = rollout(batch=1, length=6)
    t = r + 0.01
    t[0, 2] = float("nan")
    r[0, 4] = float("-inf")
    m = M.compute_mismatch_metrics(r, t, torch.ones_like(r))
    assert m["mismatch/n_nonfinite"] == 2
    assert m["mismatch/n_tokens"] == 4
    assert m["mismatch/abs_log_ratio_mean"] == pytest.approx(0.01, rel=1e-9)


def test_position_buckets_have_exact_boundaries():
    length = 600
    r = rollout(batch=2, length=length)
    offset = torch.zeros(length, dtype=torch.float64)
    offset[0:128] = 0.0
    offset[128:512] = 0.05
    offset[512:] = 0.3
    mask = torch.ones_like(r)
    mask[1, 300:] = 0  # second response is 300 tokens long
    m = M.compute_mismatch_metrics(r, r + offset, mask)

    assert m["mismatch/pos_0_128/n_tokens"] == 2 * 128
    assert m["mismatch/pos_128_512/n_tokens"] == (512 - 128) + (300 - 128)
    assert m["mismatch/pos_512_plus/n_tokens"] == 600 - 512
    assert m["mismatch/n_tokens"] == 600 + 300

    assert m["mismatch/pos_0_128/abs_log_ratio_mean"] == 0.0
    assert m["mismatch/pos_0_128/is_ratio_max"] == 1.0
    assert m["mismatch/pos_128_512/abs_log_ratio_mean"] == pytest.approx(0.05, rel=1e-9)
    assert m["mismatch/pos_128_512/frac_abs_log_ratio_gt_0p1"] == 0.0
    assert m["mismatch/pos_512_plus/abs_log_ratio_mean"] == pytest.approx(0.3, rel=1e-9)
    assert m["mismatch/pos_512_plus/frac_abs_log_ratio_gt_0p1"] == 1.0
    assert m["mismatch/pos_512_plus/k3_kl"] == pytest.approx(math.expm1(0.3) - 0.3, rel=1e-9)
    # The overall mean is the token-weighted mean of the buckets.
    expected = (0.05 * (384 + 172) + 0.3 * 88) / 900
    assert m["mismatch/abs_log_ratio_mean"] == pytest.approx(expected, rel=1e-9)


def test_empty_bucket_and_empty_batch_report_zero_tokens_and_nan():
    r = rollout(batch=2, length=100)  # nothing reaches position 128
    m = M.compute_mismatch_metrics(r, r + 0.01, torch.ones_like(r))
    assert m["mismatch/pos_0_128/n_tokens"] == 200
    for bucket in ("pos_128_512", "pos_512_plus"):
        assert m[f"mismatch/{bucket}/n_tokens"] == 0
        assert math.isnan(m[f"mismatch/{bucket}/abs_log_ratio_mean"])
        assert math.isnan(m[f"mismatch/{bucket}/is_ratio_max"])

    empty = M.compute_mismatch_metrics(r, r, torch.zeros_like(r))
    assert empty["mismatch/n_tokens"] == 0
    assert math.isnan(empty["mismatch/k3_kl"])


def test_metric_keys_matches_what_is_returned():
    r = rollout(batch=1, length=4)
    m = M.compute_mismatch_metrics(r, r, torch.ones_like(r), prefix="x")
    assert list(m) == M.metric_keys("x")
    assert all(isinstance(v, int | float) for v in m.values())


def test_shape_mismatch_raises():
    r = rollout(batch=2, length=8)
    with pytest.raises(ValueError, match="shape mismatch"):
        M.compute_mismatch_metrics(r, r[:, :7], torch.ones_like(r))
    with pytest.raises(ValueError, match="dimensions"):
        M.compute_mismatch_metrics(r[0], r[0], torch.ones_like(r[0]))


def test_histogram_counts_and_bins():
    assert list(M.HIST_EDGES) == sorted(M.HIST_EDGES) and len(M.HIST_EDGES) == 142
    r = torch.zeros(1, 600, dtype=torch.float64) - 1.0
    x = torch.zeros(1, 600, dtype=torch.float64)
    x[0, 0] = 0.5  # position 0
    x[0, 1] = -0.5
    x[0, 200] = 0.02  # position 200
    x[0, 550] = 50.0  # beyond the last edge: overflow bin
    x[0, 551] = -50.0
    log_ratio, position, _ = M.token_log_ratios(r, r + x, torch.ones_like(r))
    rows = M.log_ratio_histogram(log_ratio, position)

    by_bucket = {}
    for row in rows:
        by_bucket.setdefault(row["bucket"], []).append(row)
    assert set(by_bucket) == {"all", "pos_0_128", "pos_128_512", "pos_512_plus"}
    assert all(len(v) == len(M.HIST_EDGES) + 1 for v in by_bucket.values())
    assert sum(r_["count"] for r_ in by_bucket["all"]) == 600
    assert sum(r_["count"] for r_ in by_bucket["pos_0_128"]) == 128
    assert sum(r_["count"] for r_ in by_bucket["pos_128_512"]) == 384
    assert sum(r_["count"] for r_ in by_bucket["pos_512_plus"]) == 88

    def bin_of(bucket, value):
        hits = [r_ for r_ in by_bucket[bucket] if r_["bin_lo"] <= value < r_["bin_hi"]]
        assert len(hits) == 1
        return hits[0]

    assert bin_of("all", 0.0)["count"] == 595  # exact zeros land in the central bin
    assert (bin_of("all", 0.0)["bin_lo"], bin_of("all", 0.0)["bin_hi"]) == (-1e-6, 1e-6)
    assert bin_of("all", 0.5)["count"] == 1 and bin_of("all", -0.5)["count"] == 1
    assert bin_of("pos_128_512", 0.02)["count"] == 1 and bin_of("pos_0_128", 0.02)["count"] == 0
    assert by_bucket["all"][-1]["count"] == 1 and by_bucket["all"][-1]["bin_hi"] == math.inf
    assert by_bucket["all"][0]["count"] == 1 and by_bucket["all"][0]["bin_lo"] == -math.inf
