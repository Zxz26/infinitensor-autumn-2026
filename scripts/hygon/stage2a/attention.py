"""SigLIP non-causal dense attention on packed [B, S, 3, 16, 72] QKV."""

import ninetoothed.language as ntl

BLOCK_M: int = 64
BLOCK_N: int = 64
LAST_M: int = 63
LAST_N: int = 63


def vision_layout(query, key, value, seq_len, batch_stride, out):
    def tile_block(tensor):
        tiled = tensor.tile((1, 1, BLOCK_M, 128))
        tiled.dtype = tiled.dtype.squeeze((0, 1))
        return tiled

    return (
        tile_block(query),
        tile_block(key),
        tile_block(value),
        seq_len,
        batch_stride,
        tile_block(out),
    )


# Packed [B, S, 3, 16, 72]: online softmax(Q @ K.T / sqrt(72)) @ V, non-causal.
def vision_dense_attn(query, key, value, seq_len, batch_stride, out):
    pid = ntl.program_id(0)
    num_q_blocks = (seq_len + LAST_M) // BLOCK_M
    q_block = pid % num_q_blocks
    batch_head = pid // num_q_blocks
    batch_idx = batch_head // 16
    head_idx = batch_head % 16

    q_rows = q_block * BLOCK_M + ntl.arange(0, BLOCK_M)
    safe_q_rows = ntl.minimum(q_rows, seq_len - 1)
    dim_idx = ntl.arange(0, 128)
    dim_valid = dim_idx < 72
    safe_dim = ntl.minimum(dim_idx, 71)

    base_offset = batch_idx * batch_stride + head_idx * 72
    q_base = query.source.data_ptr() + base_offset
    k_base = key.source.data_ptr() + base_offset
    v_base = value.source.data_ptr() + base_offset

    q_tile = ntl.where(
        dim_valid[None, :],
        ntl.load(q_base + safe_q_rows[:, None] * 3456 + safe_dim[None, :]),
        0.0,
    ).to(ntl.bfloat16)

    acc = ntl.zeros((BLOCK_M, 128), dtype=ntl.float32)
    running_sum = ntl.full((BLOCK_M,), 0.0, dtype=ntl.float32)
    running_max = ntl.full((BLOCK_M,), -1e20, dtype=ntl.float32)

    kv_offsets = ntl.arange(0, BLOCK_N)
    num_kv_blocks = (seq_len + LAST_N) // BLOCK_N
    for kv_block in range(0, num_kv_blocks):
        kv_cols = kv_block * BLOCK_N + kv_offsets
        col_valid = kv_cols < seq_len
        safe_kv_cols = ntl.minimum(kv_cols, seq_len - 1)

        k_tile_t = ntl.where(
            dim_valid[:, None],
            ntl.load(k_base + safe_kv_cols[None, :] * 3456 + safe_dim[:, None]),
            0.0,
        ).to(ntl.bfloat16)

        scores = ntl.dot(q_tile, k_tile_t) * 0.11785113019775792
        scores = ntl.where(col_valid[None, :], scores, -1e20)

        new_max = ntl.maximum(running_max, ntl.max(scores, 1))
        probs = ntl.where(
            col_valid[None, :],
            ntl.exp2((scores - new_max[:, None]) * 1.44269504089),
            0.0,
        )
        rescale = ntl.exp2((running_max - new_max) * 1.44269504089)

        v_tile = ntl.where(
            dim_valid[None, :],
            ntl.load(v_base + safe_kv_cols[:, None] * 3456 + safe_dim[None, :]),
            0.0,
        ).to(ntl.bfloat16)

        acc = acc * rescale[:, None] + ntl.dot(probs.to(ntl.bfloat16), v_tile)
        running_sum = running_sum * rescale + ntl.sum(probs, 1)
        running_max = new_max

    out = acc / running_sum[:, None]
