"""Row-reduction BF16 recipes: LayerNorm and in-place FusedAddRmsNorm."""

import ninetoothed.language as ntl

BLOCK: int = 2048


def layer_layout(src, weight, bias, width, out):
    return (
        src.tile((1, BLOCK)),
        weight.tile((1, BLOCK)),
        bias.tile((1, BLOCK)),
        width,
        out.tile((1, BLOCK)),
    )


# [rows, width] LayerNorm with row-broadcast weight/bias; mask padded lanes.
def layer_app(src, weight, bias, width, out):
    values = src.to(ntl.float32)
    mean = ntl.sum(values, axis=1) / width
    delta = values - mean[:, None]
    valid = ntl.arange(0, BLOCK) < width
    variance = ntl.sum(ntl.where(valid, delta * delta, 0.0), axis=1) / width
    norm = delta * ntl.rsqrt(variance + 1e-5)[:, None]
    out = norm * weight.to(ntl.float32) + bias.to(ntl.float32)


def rms_layout(src, residual, weight, width, out, summed):
    return (
        src.tile((1, BLOCK)),
        residual.tile((1, BLOCK)),
        weight.tile((1, BLOCK)),
        width,
        out.tile((1, BLOCK)),
        summed.tile((1, BLOCK)),
    )


# [rows, width] in-place: residual += src, src = RMSNorm(residual) * weight.
def rms_app(src, residual, weight, width, out, summed):
    residual_sum = (src.to(ntl.float32) + residual.to(ntl.float32)).to(ntl.bfloat16)
    values = residual_sum.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(values * values, axis=1) / width + 1e-6)
    out = values * inv[:, None] * weight.to(ntl.float32)
    summed = residual_sum
