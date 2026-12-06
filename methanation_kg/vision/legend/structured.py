# -*- coding: utf-8 -*-
import math

import cv2
import numpy as np


def _components(mask, min_area=2):
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        out.append({'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h),
                    'area': int(area), 'cx': float(centers[i][0]),
                    'cy': float(centers[i][1])})
    return out


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1e-9, aa + bb - inter)


def _candidate_palette(img):
    pixels = img.reshape(-1, 3)
    mx = pixels.max(axis=1)
    mn = pixels.min(axis=1)
    keep = ((mx - mn) > 35) | (mx < 140)
    pixels = pixels[keep]
    if len(pixels) < 10:
        pixels = img.reshape(-1, 3)
    bins = (pixels // 32).astype(np.int16)
    keys, counts = np.unique(bins, axis=0, return_counts=True)
    order = np.argsort(-counts)
    palette = []
    for idx in order:
        key = keys[idx]
        selected = pixels[np.all(bins == key, axis=1)]
        color = np.median(selected, axis=0)
        if all(np.linalg.norm(color - np.asarray(old)) > 35 for old in palette):
            palette.append(color.tolist())
        if len(palette) >= 10:
            break
    return palette or [[0.0, 0.0, 0.0]]


def _sample_component_color(img, comp):
    x0, y0 = max(0, comp['x']), max(0, comp['y'])
    x1 = min(img.shape[1], comp['x'] + comp['w'])
    y1 = min(img.shape[0], comp['y'] + comp['h'])
    pixels = img[y0:y1, x0:x1].reshape(-1, 3)
    if not len(pixels):
        return None
    mx, mn = pixels.max(axis=1), pixels.min(axis=1)
    keep = (mx < 245) | ((mx - mn) > 25)
    pixels = pixels[keep]
    if len(pixels) < 2:
        return None
    bins = (pixels // 32).astype(np.int16)
    keys, counts = np.unique(bins, axis=0, return_counts=True)
    top = keys[int(np.argmax(counts))]
    selected = pixels[np.all(bins == top, axis=1)]
    return [float(v) for v in np.median(selected, axis=0)]


def _sample_row_color(img, row):
    sw = row['swatch']
    s = max(0.6, img.shape[1] / 300.0)
    x1 = max(0, int(row['tx0'] - 2 * s))
    x0 = max(0, x1 - int(65 * s))
    half_y = max(8 * s, sw['h'])
    y0 = max(0, int(sw['cy'] - half_y))
    y1 = min(img.shape[0], int(sw['cy'] + half_y + 1))
    region = img[y0:y1, x0:x1]
    if region.size:
        mx, mn = region.max(axis=2), region.min(axis=2)
        mask = (((mx - mn) > 45) & (mx > 70)).astype(np.uint8)
        for comp in sorted(_components(mask, 2), key=lambda c: c['x']):
            if not (2 * s <= comp['w'] <= 65 * s and 1 * s <= comp['h'] <= 34 * s):
                continue
            color = _sample_component_color(region, comp)
            if color is not None and np.ptp(color) > 40:
                return color
    return _sample_component_color(img, sw)


def detect_legend_blocks(img, target_bgrs=None):
    original_h, original_w = img.shape[:2]
    norm_scale = 600.0 / original_w
    if abs(norm_scale - 1.0) > 1e-6:
        img = cv2.resize(img, (600, round(original_h * norm_scale)),
                         interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    s = max(0.6, w / 300.0)
    if target_bgrs is None:
        target_bgrs = _candidate_palette(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if (gray > 220).mean() < 0.35 and gray.std() > 35:
        return [], {'semantic_reject': 'non_chart_low_white_fraction',
                    'normalization_scale': norm_scale, 'direct_labels': []}
    text_mask = (gray < 145).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    text_all = _components(text_mask, max(2, round(2 * s * s)))
    text = []
    text_colored = []
    for c in text_all:
        if c['h'] <= 34 * s and c['w'] <= 50 * s and c['area'] <= 700 * s * s:
            reg = img[c['y']:c['y'] + c['h'], c['x']:c['x'] + c['w']]
            pixels = reg[text_mask[c['y']:c['y'] + c['h'],
                                   c['x']:c['x'] + c['w']] > 0]
            colored = False
            if len(pixels):
                median_bgr = np.median(pixels, axis=0)
                colored = np.ptp(median_bgr) > 45
            if colored:
                text_colored.append(c)
            else:
                text.append(c)

    candidates = []
    direct_labels = []
    unique_targets = []
    for target in target_bgrs:
        target = np.asarray(target, dtype=np.float32)
        if any(np.linalg.norm(target - np.asarray(old, dtype=np.float32)) < 15
               for old in unique_targets):
            continue
        unique_targets.append(target.tolist())
        dist = np.sqrt(((img.astype(np.float32) - target) ** 2).sum(axis=2))
        target_uint = np.uint8([[target]])
        target_hsv = cv2.cvtColor(target_uint, cv2.COLOR_BGR2HSV)[0, 0]
        if target_hsv[1] >= 40 and target.max() - target.min() >= 40:
            hue_delta = np.abs(hsv[:, :, 0].astype(np.int16) - int(target_hsv[0]))
            hue_delta = np.minimum(hue_delta, 180 - hue_delta)
            mask = ((hue_delta <= 12) & (hsv[:, :, 1] > 45)
                    & (hsv[:, :, 2] > 40)).astype(np.uint8)
        else:
            mask = (dist < 70).astype(np.uint8)
        comps = _components(mask, max(2, round(1.0 * s)))
        for c in comps:
            if not (3 * s <= c['w'] <= 65 * s and 1 * s <= c['h'] <= 34 * s):
                continue
            if c['area'] > 900 * s * s or c['w'] / max(c['h'], 1) > 12:
                continue
            ytol = max(8 * s, c['h'] * 1.1)
            xstart = c['x'] + c['w'] + 2 * s
            xend = min(w, xstart + 190 * s)
            nearby = sorted([t for t in text
                             if abs(t['cy'] - c['cy']) <= ytol
                             and xstart <= t['x'] <= xend], key=lambda t: t['x'])
            row_text = []
            for t in nearby:
                if not row_text:
                    row_text = [t]
                    continue
                gap = t['x'] - max(q['x'] + q['w'] for q in row_text)
                if gap > 14 * s:
                    break
                row_text.append(t)
            colored_nearby = [t for t in text_colored
                              if abs(t['cy'] - c['cy']) <= ytol
                              and ((xstart <= t['x'] <= xend)
                                   or (c['x'] - 190 * s <= t['x'] + t['w']
                                       <= c['x'] - 2 * s))]
            colored_nearby.sort(key=lambda t: t['x'])
            groups = []
            for t in colored_nearby:
                if groups and t['x'] - max(q['x'] + q['w'] for q in groups[-1]) <= 14 * s:
                    groups[-1].append(t)
                else:
                    groups.append([t])
            groups = [g for g in groups if len(g) >= 2]
            if groups:
                g = min(groups, key=lambda q: abs(np.mean([t['cx'] for t in q]) - c['cx']))
                dx0 = min(t['x'] for t in g)
                dx1 = max(t['x'] + t['w'] for t in g)
                if dx1 - dx0 >= 12 * s:
                    direct_labels.append({
                        'box': [dx0 - 2 * s, min(t['y'] for t in g) - 2 * s,
                                dx1 + 2 * s, max(t['y'] + t['h'] for t in g) + 2 * s],
                        'target': target.tolist(), 'n_components': len(g)})
            if len(row_text) < 2:
                continue
            tx0 = min(t['x'] for t in row_text)
            tx1 = max(t['x'] + t['w'] for t in row_text)
            if tx1 - tx0 < 12 * s:
                continue
            text_area = sum(t['area'] for t in row_text)
            score = (math.log1p(text_area) + 0.45 * len(row_text)
                     - 0.5 * (tx1 - tx0) / (120 * s))
            candidates.append({'swatch': c, 'text': row_text, 'score': score,
                               'target': target.tolist(), 'tx0': tx0, 'tx1': tx1})

    candidates.sort(key=lambda r: r['score'], reverse=True)
    rows = []
    for cand in candidates:
        c = cand['swatch']
        if any(abs(c['cx'] - old['swatch']['cx']) < 12 * s
               and abs(c['cy'] - old['swatch']['cy']) < 9 * s
               for old in rows):
            continue
        rows.append(cand)

    columns = []
    for row in sorted(rows, key=lambda r: r['swatch']['cx']):
        if columns and abs(row['swatch']['cx'] - columns[-1]['x']) <= 14 * s:
            columns[-1]['rows'].append(row)
            columns[-1]['x'] = float(np.median(
                [r['swatch']['cx'] for r in columns[-1]['rows']]))
        else:
            columns.append({'x': row['swatch']['cx'], 'rows': [row]})

    blocks = []
    diagnostics = []
    for col in columns:
        ordered = []
        for row in sorted(col['rows'], key=lambda r: r['score'], reverse=True):
            if any(abs(row['swatch']['cy'] - old['swatch']['cy']) < 12 * s
                   for old in ordered):
                continue
            ordered.append(row)
        ordered.sort(key=lambda r: r['swatch']['cy'])
        groups = []
        for row in ordered:
            if groups:
                gap = row['swatch']['cy'] - groups[-1][-1]['swatch']['cy']
                if gap <= 42 * s:
                    groups[-1].append(row)
                    continue
            groups.append([row])
        for group in groups:
            if len(group) < 2:
                continue
            ys = [r['swatch']['cy'] for r in group]
            gaps = np.diff(ys)
            typical_gap = max(1.0, float(np.median(gaps))) if len(gaps) else 1.0
            gap_limit = max(16 * s, 2.2 * typical_gap)
            split_groups = []
            current = [group[0]]
            for prev, cur in zip(group[:-1], group[1:]):
                gap = cur['swatch']['cy'] - prev['swatch']['cy']
                if gap > gap_limit:
                    split_groups.append(current)
                    current = []
                current.append(cur)
            split_groups.append(current)
            for g in split_groups:
                if len(g) < 2:
                    continue
                xs = [r['swatch']['cx'] for r in g]
                if max(xs) - min(xs) > 24 * s:
                    continue
                x0 = min(min(r['swatch']['x'], r['tx0']) for r in g)
                y0 = min(r['swatch']['y'] for r in g)
                x1 = max(max(r['swatch']['x'] + r['swatch']['w'], r['tx1']) for r in g)
                y1 = max(max(r['swatch']['y'] + r['swatch']['h'],
                             max(t['y'] + t['h'] for t in r['text'])) for r in g)
                pad = 3 * s
                box = [max(0, x0 - pad), max(0, y0 - pad),
                       min(w, x1 + pad), min(h, y1 + pad)]
                if box[3] >= 0.985 * h and box[1] > 0.65 * h:
                    continue
                mean_score = float(np.mean([r['score'] for r in g]))
                conf = min(0.99, 0.35 + 0.08 * len(g) + 0.025 * mean_score)
                blocks.append({'box': box, 'confidence': conf, 'n_rows': len(g),
                               'rows': g})
                diagnostics.append({'box': box, 'n_rows': len(g), 'score': mean_score})

    blocks.sort(key=lambda b: b['confidence'], reverse=True)
    kept = []
    for block in blocks:
        target = None
        for old in kept:
            a, b = block['box'], old['box']
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * \
                max(0, min(a[3], b[3]) - max(a[1], b[1]))
            amin = min((a[2] - a[0]) * (a[3] - a[1]),
                       (b[2] - b[0]) * (b[3] - b[1]))
            if inter / max(1.0, amin) > 0.25:
                target = old
                break
        if target is None:
            kept.append(block)
        else:
            a, b = block['box'], target['box']
            union = [min(a[0], b[0]), min(a[1], b[1]),
                     max(a[2], b[2]), max(a[3], b[3])]
            union_area = (union[2] - union[0]) * (union[3] - union[1])
            if union_area <= 0.42 * w * h:
                target['box'] = union
                target['confidence'] = max(block['confidence'], target['confidence'])
                target['n_rows'] = max(block['n_rows'], target['n_rows'])
                target['rows'].extend(block['rows'])
    direct = []
    for label in sorted(direct_labels, key=lambda d: d['box'][1]):
        if any(_iou(label['box'], old['box']) > 0.25 for old in direct):
            continue
        direct.append(label)
    accepted = [b for b in kept if b['confidence'] >= 0.80
                and (b['box'][2] - b['box'][0]) * (b['box'][3] - b['box'][1])
                <= 0.45 * w * h]
    if len(direct) >= 8 and not any(b['n_rows'] >= 4 for b in accepted):
        accepted = []
    for b in accepted:
        mask_boxes = []
        ink_boxes = []
        for row in b.get('rows', []):
            sw = row['swatch']
            row['sampled_bgr'] = _sample_row_color(img, row)
            texts = row['text']
            for comp in [sw] + texts:
                pad = 0.6 * s
                ink_boxes.append([(comp['x'] - pad) / norm_scale,
                                  (comp['y'] - pad) / norm_scale,
                                  (comp['x'] + comp['w'] + pad) / norm_scale,
                                  (comp['y'] + comp['h'] + pad) / norm_scale])
            pad = 1.5 * s
            x0 = min(sw['x'], row['tx0']) - pad
            y0 = min(sw['y'], min(t['y'] for t in texts)) - pad
            x1 = max(sw['x'] + sw['w'], row['tx1']) + pad
            y1 = max(sw['y'] + sw['h'],
                     max(t['y'] + t['h'] for t in texts)) + pad
            mask_boxes.append([x0 / norm_scale, y0 / norm_scale,
                               x1 / norm_scale, y1 / norm_scale])
        b['mask_boxes'] = mask_boxes
        b['ink_boxes'] = ink_boxes
        b['box'] = [v / norm_scale for v in b['box']]
    for d in diagnostics:
        d['box'] = [v / norm_scale for v in d['box']]
    for d in direct:
        d['box'] = [v / norm_scale for v in d['box']]
    return accepted, {'candidate_rows': len(rows), 'column_count': len(columns),
                      'normalization_scale': norm_scale,
                      'rejected_low_score': len(kept) - len(accepted),
                      'direct_labels': direct,
                      'block_candidates': diagnostics}
