"""IQuest QFA exact-max probability replay for calibration and diagnostics."""

import math

import torch


def exact_max_pv(scores, values, *, p_scale, block_size, sink_logits=None):
    """Replay the online P cast with already masked FP32 scores and dequantized V.

    The iquestn2tgdpmax kernel stores row_max - log(p_scale). Apply the sink after
    the attention output has been cast to the model dtype, as in vLLM-Ascend.
    """
    if block_size < 1 or not 0 < p_scale <= 448:
        raise ValueError("QFA P replay requires a positive block size and 0 < p_scale <= 448")
    rows = scores.shape[:-1]
    running_max = scores.new_full((*rows, 1), -torch.inf)
    denominator = scores.new_zeros((*rows, 1))
    numerator = scores.new_zeros((*rows, values.shape[-1]))
    log_scale = math.log(p_scale)

    for start in range(0, scores.shape[-1], block_size):
        stop = start + block_size
        tile = scores[..., start:stop]
        tile_max = tile.amax(dim=-1, keepdim=True) - log_scale
        next_max = torch.maximum(running_max, tile_max)
        # Before the first visible key, both maxima can be -inf (sliding window).
        safe_max = torch.where(torch.isneginf(next_max), 0.0, next_max)
        rescale = torch.exp(running_max - safe_max)
        raw = torch.exp(tile - safe_max)
        denominator = denominator * rescale + raw.sum(dim=-1, keepdim=True)
        rounded = raw.to(torch.float8_e4m3fn).float()
        numerator = numerator * rescale + torch.matmul(rounded, values[..., start:stop, :].float())
        running_max = next_max

    visible = denominator > 0
    safe_denominator = torch.where(visible, denominator, 1.0)
    output = (numerator / safe_denominator).to(values.dtype)
    if sink_logits is not None:
        # The shifted maximum cancels log(p_scale) in sum(raw), giving the true LSE.
        lse = running_max + torch.log(safe_denominator)
        factor = torch.where(visible, torch.sigmoid(lse - sink_logits), 0.0)
        output = (output.float() * factor).to(values.dtype)
    return output
