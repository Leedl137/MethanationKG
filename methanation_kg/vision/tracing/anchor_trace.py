"""Anchor-seeded column tracer.

The production tracer walks columns from the left edge and only looks at the
run nearest the previous y, so one wrong column (legend stroke, crossing curve)
drags the whole path away.  This tracer solves the same problem globally:

  * the colour mask defines the allowed pixels,
  * the VLM anchors (temperature -> value) pin the path at known columns,
  * a small dynamic program minimises  ink cost + slope cost  over the columns,

so the path cannot drift away from an anchor and keeps to the stroke centre
instead of its upper edge.
"""
import numpy as np


def colour_mask(img_bgr, frame, target_bgr, tol=60.0, border=3):
    x0, y0, x1, y1 = [int(v) for v in frame]
    sub = img_bgr[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt(((sub - np.array(target_bgr, np.float32)) ** 2).sum(2))
    mask = (d < tol).astype(np.uint8)
    b = border
    if b:
        mask[:b, :] = 0
        mask[-b:, :] = 0
        mask[:, :b] = 0
        mask[:, -b:] = 0
    return mask


def trace(mask, anchors, lam=0.55, ink_pen=12.0, max_step=12,
          anchor_pen=80.0, anchor_tol=7):
    """Return [(col, row)] for the cheapest path through the mask.

    anchors: [(col, row)] in mask coordinates (may be empty).
    """
    H, W = mask.shape
    if H == 0 or W == 0 or mask.sum() == 0:
        return []
    anchors = [(int(round(c)), int(round(r))) for c, r in anchors
               if 0 <= c < W and 0 <= r < H]
    cost = np.full(H, 40.0)
    for c, r in anchors:
        if c <= 3:
            cost[:] = np.minimum(cost, 40.0 + np.abs(np.arange(H) - r))
    if not np.isfinite(cost).any():
        cost = np.full(H, 40.0)
    back = np.zeros((W, H), np.int16)
    amap = {}
    for c, r in anchors:
        amap.setdefault(c, []).append(r)
    for c in range(W):
        prev = cost
        best = np.full(H, 1e9)
        arg = np.zeros(H, np.int16)
        for dy in range(-max_step, max_step + 1):
            idx = np.arange(H) + dy
            ok = (idx >= 0) & (idx < H)
            cand = np.full(H, 1e9)
            cand[ok] = prev[idx[ok]] + lam * abs(dy)
            m = cand < best
            best[m] = cand[m]
            arg[m] = dy
        data = np.where(mask[:, c] > 0, 0.0, ink_pen)
        for r in amap.get(c, []):
            near = np.abs(np.arange(H) - r) <= anchor_tol
            data = data + np.where(near, 0.0, anchor_pen)
        cost = best + data
        back[c] = arg
    end = int(np.argmin(cost))
    path = []
    y = end
    for c in range(W - 1, -1, -1):
        path.append((c, int(y)))
        y = int(y + back[c, y])
        y = max(0, min(H - 1, y))
    path.reverse()
    return path


def centres(mask, path, half=3):
    """Snap each path point to the centre of its ink run in that column."""
    out = []
    H = mask.shape[0]
    for c, r in path:
        col = mask[:, c]
        if col[r] == 0:
            out.append((c, r))
            continue
        lo = r
        while lo > 0 and col[lo - 1]:
            lo -= 1
        hi = r
        while hi < H - 1 and col[hi + 1]:
            hi += 1
        out.append((c, (lo + hi) / 2.0))
    return out


def lab_models(targets):
    import cv2
    out = []
    for t in targets:
        bgr = np.uint8([[list(t)]])
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        out.append(lab)
    return out


def assign_classes(img_bgr, frame, targets, max_dist=48.0, border=3):
    """Nearest-colour assignment: returns (class_id_map, dist_map)."""
    import cv2
    x0, y0, x1, y1 = [int(v) for v in frame]
    lab = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    models = lab_models(targets)
    H, W = lab.shape[:2]
    dists = np.stack([np.sqrt(((lab - m) ** 2).sum(2)) for m in models], 0)
    best = dists.argmin(0)
    bd = dists.min(0)
    cls = np.where(bd <= max_dist, best + 1, 0).astype(np.uint8)
    b = border
    if b:
        cls[:b, :] = 0; cls[-b:, :] = 0; cls[:, :b] = 0; cls[:, -b:] = 0
    return cls, bd


def runs_profile(cls, k):
    """For every column, [(centre, weight)] of the class-k runs."""
    H, W = cls.shape
    cols = []
    for c in range(W):
        col = cls[:, c] == k
        if not col.any():
            cols.append([])
            continue
        idx = np.where(col)[0]
        splits = np.where(np.diff(idx) > 1)[0]
        groups = np.split(idx, splits + 1)
        cols.append([(float(g.mean()), float(len(g))) for g in groups if len(g) >= 1])
    return cols


def solve_path(cols, anchors_px, lam=0.8, gap_pen=6.0, anchor_w=0.35,
               max_step=14):
    """DP over run centres with full backtracking."""
    W = len(cols)
    if W == 0:
        return []
    amap = {}
    for c, r in anchors_px:
        c = int(round(c))
        if 0 <= c < W:
            amap.setdefault(c, []).append(r)
    states_hist, cost_hist, back_hist = [], [], []
    prev_states, prev_cost = [], []
    for c in range(W):
        cands = cols[c]
        if cands:
            states = [y for y, _w in cands]
        elif prev_states:
            states = [prev_states[0], prev_states[-1]]
        else:
            states = [0.0]
        costs, args = [], []
        for y in states:
            if not prev_states:
                costs.append(0.0); args.append(-1); continue
            best, bj = 1e9, -1
            for j, py in enumerate(prev_states):
                dy = abs(y - py)
                v = prev_cost[j] + lam * min(dy, max_step) + (gap_pen if not cands else 0.0)
                if v < best:
                    best, bj = v, j
            costs.append(best); args.append(bj)
        if amap.get(c):
            for i, y in enumerate(states):
                costs[i] += anchor_w * min(abs(y - a) for a in amap[c])
        states_hist.append(states)
        cost_hist.append(costs)
        back_hist.append(args)
        prev_states, prev_cost = states, costs
    j = int(np.argmin(cost_hist[-1]))
    path = []
    for c in range(W - 1, -1, -1):
        y = states_hist[c][j]
        path.append((c, y))
        j = back_hist[c][j]
        if j < 0:
            break
    path.reverse()
    return path


def keep_large(mask, min_area=120):
    """Drop small components: dashed reference lines break into short dashes,
    a solid data curve (line + markers) stays one large component."""
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = mask[lab == i]
    return out


def path_coverage(mask, path):
    """Fraction of path columns that actually sit on ink."""
    if not path:
        return 0.0
    hit = 0
    for c, r in path:
        c = int(c); r = int(round(r))
        if 0 <= c < mask.shape[1] and 0 <= r < mask.shape[0] and mask[r, c]:
            hit += 1
    return hit / len(path)


def markers(mask, wmin=4, wmax=16, fill=0.45):
    """Marker blobs: compact, roughly square components on the curve."""
    import cv2
    n, lab, st, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if not (wmin <= w <= wmax and wmin <= h <= wmax):
            continue
        if area / float(w * h) < fill:
            continue
        if not (0.55 <= w / float(h) <= 1.8):
            continue
        out.append((float(cent[i][0]), float(cent[i][1])))
    out.sort()
    return out
