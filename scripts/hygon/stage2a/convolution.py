"""Declarative 6D zero-copy patch convolution with clamped 1D bias."""

import ninetoothed.language as ntl

BLOCK_M: int = 64
BLOCK_N: int = 64
BLOCK_K: int = 32


def _make_patch_tiles(patch_input, weight, out):
    result = out.flatten(end_dim=3).permute((1, 0)).tile((BLOCK_M, BLOCK_N))
    patches = patch_input.flatten(end_dim=3).flatten(start_dim=1).permute((1, 0))

    weight_tiles = (
        weight.permute((1, 0))
        .tile((BLOCK_M, BLOCK_K))
        .tile((1, -1))
        .expand((-1, result.shape[1]))
    )
    weight_tiles.dtype = weight_tiles.dtype.squeeze(0)

    patch_tiles = (
        patches.tile((BLOCK_K, BLOCK_N))
        .tile((-1, 1))
        .expand((result.shape[0], -1))
    )
    patch_tiles.dtype = patch_tiles.dtype.squeeze(1)
    return patch_tiles, weight_tiles, result


def patch_layout(patch_input, weight, bias, out_channels, out):
    patch_tiles, weight_tiles, result = _make_patch_tiles(patch_input, weight, out)
    return patch_tiles, weight_tiles, bias.tile((BLOCK_M, BLOCK_N)), out_channels, result


# [N, OH, OW, C, KH, KW] patches, Y = W @ patch + bias in channel-major order.
def patch_conv_bias(patch_tiles, weight_tiles, bias, out_channels, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k_idx in range(weight_tiles.shape[0]):
        acc += ntl.dot(weight_tiles[k_idx], patch_tiles[k_idx])
    # Clamp 1D bias offsets so arbitrary out_channels never read past buffer.
    safe_channel = ntl.minimum(bias.offsets(0), out_channels - 1)
    bias_vec = ntl.load(bias.source.data_ptr() + safe_channel).to(ntl.float32)
    out = acc + bias_vec[:, None]
