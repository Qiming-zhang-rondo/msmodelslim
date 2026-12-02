"""Stream BF16 pre-cache V into mergeable, exact absolute-value histograms."""

from pathlib import Path

import numpy as np


CHANNELS = 128
CANDIDATES = ("baseline", "+1", "+2", "-1", "unit")


class VHistogram:
    def __init__(self):
        self.low = 0
        self.counts = np.empty((0, CHANNELS), dtype=np.int64)
        self.source_zero = np.zeros(CHANNELS, dtype=np.int64)

    @property
    def tokens(self):
        return int(self.source_zero[0] + self.counts[:, 0].sum())

    def _cover(self, lo, hi):
        """Allocate only the observed positive BF16 exponent span [lo, hi)."""
        old_hi = self.low + len(self.counts)
        if len(self.counts):
            if self.low <= lo and old_hi >= hi:
                return
            lo = min(lo, self.low)
            hi = max(hi, old_hi)
        counts = np.zeros((hi - lo, CHANNELS), dtype=np.int64)
        if len(self.counts):
            counts[self.low - lo:old_hi - lo] = self.counts
        self.low, self.counts = lo, counts

    def update(self, value):
        """Accept BF16 torch tensors or NumPy uint16 arrays of raw BF16 bits."""
        if isinstance(value, np.ndarray):
            if value.dtype != np.uint16:
                raise TypeError("NumPy input must contain raw uint16 BF16 bits")
        else:
            import torch

            if value.dtype != torch.bfloat16:
                raise TypeError("Expected a BF16 pre-cache V tensor")
        if value.ndim not in (2, 3) or tuple(value.shape[1:]) not in ((128,), (1, 128)):
            raise ValueError("Expected V shaped [tokens,128] or [tokens,1,128]")
        columns = np.arange(CHANNELS)
        for start in range(0, value.shape[0], 2048):
            part = value[start:start + 2048]
            if not isinstance(part, np.ndarray):
                part = part.detach().to("cpu").contiguous().view(torch.int16).numpy().view(np.uint16)
            bits = part.reshape(-1, CHANNELS) & 0x7fff
            highest = int(bits.max())
            if highest >= 0x7f80:
                raise ValueError("Nonfinite pre-cache V cannot be fitted")
            zeros = bits == 0
            if zeros.any():
                self.source_zero += zeros.sum(axis=0)
                if highest == 0:
                    continue
                row, col = np.nonzero(~zeros)
                bins = bits[row, col]
            else:
                bins = bits
                col = columns
            lowest = int(bins.min())
            self._cover(lowest & ~127, (highest | 127) + 1)
            np.add.at(self.counts, (bins - self.low, col), 1)

    def merge(self, other):
        if len(other.counts):
            self._cover(other.low, other.low + len(other.counts))
            start = other.low - self.low
            self.counts[start:start + len(other.counts)] += other.counts
        self.source_zero += other.source_zero
        return self

    def save(self, path):
        with Path(path).open("wb") as handle:
            np.savez_compressed(handle, low=self.low, counts=self.counts, source_zero=self.source_zero)

    @classmethod
    def load(cls, path):
        hist = cls()
        with np.load(path, allow_pickle=False) as archive:
            hist.low = int(archive["low"])
            hist.counts = archive["counts"]
            hist.source_zero = archive["source_zero"]
        return hist


_PAYLOAD = np.arange(127)
_MANTISSA = _PAYLOAD % 8
_GRID = np.where(_PAYLOAD < 8, _MANTISSA / 512,
                 np.ldexp(1 + _MANTISSA / 8, _PAYLOAD // 8 - 7))
_MIDPOINTS = np.append((_GRID[1:] + _GRID[:-1]) / 2, np.inf)


def magnitude_payload(normalized):
    """Return saturated nearest-even E4M3FN bytes for finite magnitudes."""
    lower = np.searchsorted(_MIDPOINTS, normalized, side="left")
    return lower + ((normalized == _MIDPOINTS[lower]) & ((lower & 1) == 1))


def _e4m3_lut(abs_values, code):
    """Errors for nearest-even E4M3FN with finite saturation and subnormals."""
    scale = 2.0 ** (int(code) - 127)
    normalized = abs_values / scale
    rounded = magnitude_payload(normalized)
    error = (_GRID[rounded] * scale - abs_values) ** 2
    return error, normalized > 448, (rounded == 0) & (abs_values != 0)


def score(hist, baseline_codes):
    """Report [candidate,channel] metrics, including newly quantized zeros."""
    base = np.asarray(baseline_codes)
    if base.shape != (CHANNELS,) or base.dtype.kind not in "iu" or (base < 0).any() or (base > 254).any():
        raise ValueError("Expected 128 finite E8M0 integer codes")
    base = base.astype(np.int32)
    codes = np.stack([base, base + 1, base + 2, base - 1, np.full_like(base, 127)]).clip(0, 254)
    bits = np.arange(hist.low, hist.low + len(hist.counts), dtype=np.uint32)
    values = (bits << 16).view(np.float32).astype(np.float64)
    tables = {int(code): _e4m3_lut(values, code) for code in np.unique(codes)}
    sse = np.zeros(codes.shape)
    delta = np.zeros(codes.shape)
    clipped = np.zeros(codes.shape, dtype=np.int64)
    zero = np.zeros_like(clipped)
    for i, row in enumerate(codes):
        for current, original in np.unique(np.stack((row, base), axis=1), axis=0):
            cols = (row == current) & (base == original)
            freq = hist.counts[:, cols]
            error, clip_mask, zero_mask = tables[current]
            sse[i, cols] = np.einsum("bc,b->c", freq, error)
            delta[i, cols] = np.einsum("bc,b->c", freq, error - tables[original][0])
            clipped[i, cols] = freq[clip_mask].sum(axis=0)
            zero[i, cols] = freq[zero_mask].sum(axis=0)
    return dict(codes=codes.astype(np.uint8), sse=sse, delta_sse=delta,
                clipped=clipped, zero=zero, tokens=hist.tokens)


def select_codes(stats):
    """Minimize paired SSE differences, keeping the baseline on an exact tie."""
    indices = np.argmin(stats["delta_sse"], axis=0)
    return stats["codes"][indices, np.arange(CHANNELS)]
