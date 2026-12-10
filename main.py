"""Exact 0/1 knapsack solver (make.fun 0/1 Knapsack Blitz).

Reads one batch from /input/<id>.in (the only file in /input) and writes
one answer per case to /output/<id>.out. Falls back to stdin/stdout when
there is no /input directory (local testing).

Method, picked per case (every case meets at least one of these bounds):
  * all usable items fit -> their total value
  * n <= 30 and no DP bound is small -> meet in the middle
  * n * W small -> packed-limb (SWAR) DP over capacities, big-int ops in C
  * n * total value small -> packed-limb DP over values (min weight)

Packed-limb DP: dp[c] values live in consecutive limbs of one Python int,
one guard bit per limb absorbs the carry of a per-limb addition, and an
elementwise max/min is done with a few big-int ops (all in C).
"""

import os
import sys

_CAP_MASKS = {}


def solve_capacity(items, W):
    """Max value with weight <= W. items: list of (w, v), w <= W, v > 0."""
    total_v = 0
    for _, v in items:
        total_v += v
    bits = total_v.bit_length() + 1  # value bits + 1 guard bit
    guard = 1 << (bits - 1)
    limbs = W + 1
    key = (limbs, bits)
    masks = _CAP_MASKS.get(key)
    if masks is None:
        # repunit with 1 in the low bit of every limb
        rep = ((1 << (bits * limbs)) - 1) // ((1 << bits) - 1)
        vmask = rep * (guard - 1)  # low (bits-1) bits of every limb
        gmask = rep * guard  # guard bit of every limb
        masks = (rep, vmask, gmask, guard - 1)
        if len(_CAP_MASKS) < 512:
            _CAP_MASKS[key] = masks
    rep, vmask, gmask, lowbits = masks
    lowmask_cache = {}
    dp = 0
    for w, v in items:
        cmask = lowmask_cache.get(w)
        if cmask is None:
            # keep limbs >= w, clear value bits below limb w
            cmask = vmask & ~((1 << (w * bits)) - 1)
            lowmask_cache[w] = cmask
        cand = ((dp << (w * bits)) + v * rep) & cmask
        # elementwise max(dp, cand): guard bit set where dp >= cand
        # (borrow artefacts only flip limbs where dp == cand, harmless)
        sel = (((dp | gmask) - cand) & gmask)
        # spread each guard bit down across its limb
        sel = (sel >> (bits - 1)) * lowbits
        dp = (dp & sel) | (cand & ~sel)
    return (dp >> (W * bits)) & (guard - 1)


def solve_value(items, W):
    """Max value with weight <= W via min-weight DP over values (SWAR).

    dp[v] = min weight achieving value v (INF if impossible), packed in
    64-bit limbs: 63 value bits, guard bit at the top.
    """
    total_v = 0
    for _, v in items:
        total_v += v
    bits = 64
    guard = 1 << 63
    vmask = guard - 1
    limbs = total_v + 1
    rep = ((1 << (bits * limbs)) - 1) // ((1 << bits) - 1)
    gmask = rep * guard
    full = rep * vmask  # every value bit set in every limb
    inf = 1 << 62
    dp = rep * inf - inf  # every limb INF except limb 0 (value 0: weight 0)
    infrep = rep * inf
    per_v = {}
    for w, v in items:
        ent = per_v.get(v)
        if ent is None:
            shift = v * bits
            low = (1 << shift) - 1  # bits of the value limbs below v
            ent = (shift, rep & ~low, infrep & low)
            per_v[v] = ent
        shift, rep_high, lowinf = ent
        cand = ((dp << shift) + w * rep_high) & full
        cand |= lowinf  # values below v stay impossible
        # elementwise min(dp, cand): guard bit set where cand >= dp
        sel = (((cand | gmask) - dp) & gmask)
        # spread each guard bit down across its 63 value bits.
        # (A multiply would be huge x huge Karatsuba; shifts are linear.)
        sel = sel >> 63
        sel |= sel << 32
        sel |= sel << 16
        sel |= sel << 8
        sel |= sel << 4
        sel |= sel << 2
        sel |= sel << 1
        dp = (dp & sel) | (cand & ~sel)
    # largest v with dp[v] <= W: scan limbs from the top via bytes
    nbytes = limbs * 8
    raw = dp.to_bytes(nbytes, "little")
    for v in range(total_v, -1, -1):
        limb = int.from_bytes(raw[v * 8:(v + 1) * 8], "little") & vmask
        if limb <= W:
            return v
    return 0


def solve_mitm(items, W):
    """Meet in the middle for n <= 30. items packed as one int each:
    (weight << 40) | value (half-sums fit: value < 2^34, weight < 2^40),
    so sorting orders by weight then value."""
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]
    VMASK = (1 << 40) - 1

    def enum(part):
        sums = [0]
        for w, v in part:
            p = (w << 40) | v
            sums += [s + p for s in sums
                     if ((s >> 40) + w) <= W]
        sums.sort()
        # Pareto prune: increasing weight, strictly increasing value
        pruned = []
        best = -1
        for s in sums:
            v = s & VMASK
            if v > best:
                best = v
                pruned.append(s)
        return pruned

    L = enum(left)
    R = enum(right)
    rw = [s >> 40 for s in R]
    rv = [s & VMASK for s in R]
    import bisect
    best = 0
    for s in L:
        wl = s >> 40
        vl = s & VMASK
        rem = W - wl
        i = bisect.bisect_right(rw, rem) - 1
        if i >= 0:
            tot = vl + rv[i]
            if tot > best:
                best = tot
        elif vl > best:
            best = vl
    return best


def solve_frontier(items, W):
    """Exact Pareto-frontier DP: keep (weight, value) pairs no other pair
    beats, item by item. Fallback when no DP dimension is small."""
    front = [(0, 0)]
    for w, v in items:
        shifted = [(a + w, b + v) for a, b in front if a + w <= W]
        merged = []
        i = j = 0
        old = front
        # both lists are weight-sorted with strictly increasing values
        while i < len(old) or j < len(shifted):
            if j >= len(shifted) or (i < len(old) and old[i][0] <= shifted[j][0]):
                cand = old[i]
                i += 1
            else:
                cand = shifted[j]
                j += 1
            if not merged or cand[1] > merged[-1][1]:
                if merged and merged[-1][0] == cand[0]:
                    merged[-1] = cand
                else:
                    merged.append(cand)
        front = merged
    return front[-1][1] if front else 0


def solve_case(items, W):
    """items: usable (w <= W, v > 0) list. Returns max total value."""
    if not items:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(items)
    # Safe reduction: for each weight w, only the W//w largest values can
    # appear in an optimal solution (at most W//w items of weight w fit,
    # and a smaller value of the same weight is swappable for a larger one).
    if n > 1:
        items.sort()
        reduced = []
        i = 0
        while i < n:
            w = items[i][0]
            j = i
            while j < n and items[j][0] == w:
                j += 1
            keep = W // w
            # items[i:j] share weight w; sort their values desc, keep top
            vals = sorted((v for _, v in items[i:j]), reverse=True)[:keep]
            reduced.extend((w, v) for v in vals)
            i = j
        if len(reduced) < n:
            items = reduced
            n = len(items)
            total_v = 0
            for _, v in items:
                total_v += v
    # rough cost estimates (big-int word operations) per method
    est_cap = n * max(1, (W + 1) * (total_v.bit_length() + 1) // 64)
    est_val = n * max(1, total_v + 1)
    est_mitm = (1 << (n // 2 + 1)) if n <= 40 else 1 << 62
    m = min(est_cap, est_val, est_mitm)
    if m > 300_000_000:
        return solve_frontier(items, W)
    if est_mitm <= est_cap and est_mitm <= est_val:
        return solve_mitm(items, W)
    if est_cap <= est_val:
        return solve_capacity(items, W)
    return solve_value(items, W)


def main():
    in_path = None
    out_path = None
    try:
        names = os.listdir("/input")
        if names:
            in_path = os.path.join("/input", names[0])
            stem = os.path.splitext(names[0])[0]
            out_path = os.path.join("/output", stem + ".out")
    except OSError:
        pass
    if in_path is not None:
        with open(in_path, "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        ans = []
    else:
        t = nums[0]
        idx = 1
        ans = []
        for _ in range(t):
            n = nums[idx]
            W = nums[idx + 1]
            idx += 2
            items = []
            for _ in range(n):
                w = nums[idx]
                v = nums[idx + 1]
                idx += 2
                if w <= W and v > 0:
                    items.append((w, v))
            ans.append(str(solve_case(items, W)))
    out = ("\n".join(ans) + ("\n" if ans else "")).encode()
    if out_path is not None:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(out)
    else:
        sys.stdout.buffer.write(out)


if __name__ == "__main__":
    main()
