"""A100 / SGLang 0.5.23. All normalizations cover the entire target vocabulary."""

import torch
import triton
import triton.language as tl


@triton.jit
def _suffix_tiles(
    logits,
    rows,
    parts,
    stride: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
):
    i, tile = tl.program_id(0), tl.program_id(1)
    idx = tile * B + tl.arange(0, B)
    row = tl.load(rows + i)
    x = tl.load(logits + row * stride + idx, idx < V, other=-float("inf")).to(
        tl.float32
    )
    mx = tl.max(x, 0)
    tl.store(
        parts + i * T + tile,
        mx + tl.log(tl.sum(tl.exp(x - tl.where(mx == -float("inf"), 0.0, mx)), 0)),
    )


@triton.jit
def _chosen_logp(
    logits,
    rows,
    labels,
    parts,
    result,
    stride: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    ix = tl.arange(0, B)
    x = tl.load(parts + i * T + ix, ix < T, other=-float("inf"))
    mx = tl.max(x, 0)
    row, label = tl.load(rows + i), tl.load(labels + i)
    chosen = tl.load(logits + row * stride + label).to(tl.float32)
    tl.store(result + i, (chosen - mx) - tl.log(tl.sum(tl.exp(x - mx), 0)))


def suffix_logps(logits, rows, labels):
    count, vocab = rows.numel(), logits.shape[-1]
    tiles = triton.cdiv(vocab, 2048)
    parts = torch.empty((count, tiles), device=logits.device, dtype=torch.float32)
    result = torch.empty(count, device=logits.device, dtype=torch.float32)
    _suffix_tiles[(count, tiles)](
        logits, rows, parts, logits.stride(0), vocab, tiles, 2048
    )
    _chosen_logp[(count,)](
        logits,
        rows,
        labels,
        parts,
        result,
        logits.stride(0),
        tiles,
        triton.next_power_of_2(tiles),
    )
    return result


@triton.jit
def _tile_masses(
    P,
    Q,
    row,
    masses,
    V: tl.constexpr,
    S: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
):
    i, tile = tl.program_id(0), tl.program_id(1)
    base = (i * S + tl.load(row + i)) * V
    ix = tile * B + tl.arange(0, B)
    p = tl.load(P + base + ix, ix < V, other=0.0)
    q = tl.load(Q + base + ix, ix < V, other=0.0)
    tl.store(masses + i * T + tile, tl.sum(tl.maximum(p - q, 0.0), 0))


@triton.jit
def _residual_draw(
    P,
    Q,
    row,
    last,
    coins,
    masses,
    output,
    V: tl.constexpr,
    S: tl.constexpr,
    T: tl.constexpr,
    BT: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    tiles = tl.arange(0, BT)
    mass = tl.load(masses + i * T + tiles, tiles < T, other=0.0)
    cdf = tl.cumsum(mass, 0)
    u = tl.load(coins + i) * tl.max(cdf, 0)
    right = tl.min(tl.where((cdf > u) & (mass > 0), tiles, T), 0)
    tile = tl.where(right < T, right, tl.max(tl.where(mass > 0, tiles, 0), 0))
    before = tl.sum(tl.where(tiles == tile - 1, cdf, 0.0), 0)
    ix = tile * B + tl.arange(0, B)
    base = (i * S + tl.load(row + i)) * V
    p = tl.load(P + base + ix, ix < V, other=0.0)
    q = tl.load(Q + base + ix, ix < V, other=0.0)
    w = tl.maximum(p - q, 0.0)
    selected = tl.min(tl.where((w > 0) & (tl.cumsum(w, 0) > u - before), ix, V), 0)
    fallback = tl.max(tl.where(w > 0, ix, 0), 0)
    tl.store(output + tl.load(last + i), tl.where(selected < V, selected, fallback))


def residual_draw(p, q, row, last, coins, output):
    bs, steps, vocab = p.shape
    assert p.is_contiguous() and q.is_contiguous()
    tiles = triton.cdiv(vocab, 1024)
    mass = torch.empty((bs, tiles), dtype=torch.float32, device=p.device)
    _tile_masses[(bs, tiles)](p, q, row, mass, vocab, steps, tiles, 1024)
    _residual_draw[(bs,)](
        p,
        q,
        row,
        last,
        coins,
        mass,
        output,
        vocab,
        steps,
        tiles,
        triton.next_power_of_2(tiles),
        1024,
    )
