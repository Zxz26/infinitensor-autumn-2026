"""3D dynamic token-stride fused Q+K RotaryEmbedding (D=128, NeoX split-half)."""

import ninetoothed.language as ntl


def rope_layout(
    first_half, second_half, cos_sin_cache, positions, num_heads, out_first, out_second
):
    def tile_head(tensor):
        tiled = tensor.tile((1, 1, 64))
        tiled.dtype = tiled.dtype.squeeze((0, 1))
        return tiled

    return (
        tile_head(first_half),
        tile_head(second_half),
        tile_head(cos_sin_cache),
        tile_head(positions),
        num_heads,
        tile_head(out_first),
        tile_head(out_second),
    )


# [tokens, heads, 64] halves: (x, y) -> (x*cos - y*sin, y*cos + x*sin).
def rope_app(
    first_half, second_half, cos_sin_cache, positions, num_heads, out_first, out_second
):
    token_idx = ntl.program_id(0) // num_heads
    position = ntl.load(positions.source.data_ptr() + token_idx)
    half_idx = ntl.arange(0, 64)
    cos_val = ntl.load(
        cos_sin_cache.source.data_ptr() + position * 128 + half_idx
    ).to(ntl.float32)
    sin_val = ntl.load(
        cos_sin_cache.source.data_ptr() + position * 128 + half_idx + 64
    ).to(ntl.float32)
    x_first = first_half.to(ntl.float32)
    x_second = second_half.to(ntl.float32)
    out_first = x_first * cos_val - x_second * sin_val
    out_second = x_second * cos_val + x_first * sin_val
