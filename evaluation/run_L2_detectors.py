# -*- coding: utf-8 -*-
"""L2-A: Fair Same-Set Legend Detector & Structural Verifier Ablation
Evaluates all detectors on the EXACT SAME 224 panels (185 positive + 39 negative)
from the 5-fold paper-level split (_compare/legend_folds/fold0..4_val.txt):
  1. Zero-shot COCO YOLOv8n (yolov8n.pt)
  2. Zero-shot YOLO-World ("legend", conf=0.02 & extended prompts)
  3. Synthetic-only YOLOv8n (_compare/yolo_legend/runs/syn/weights/best.pt)
  4. Fine-tuned YOLOv8n (5-fold paper-level OOF, real panels only)
  5. Fine-tuned YOLOv8n (5-fold OOF) + Heuristic Verifier v1
  6. Fine-tuned YOLOv8n (5-fold OOF) + 10-Feature Logistic Verifier v3 (thr=0.50, 0.70)
  7. Fine-tuned YOLOv8n (5-fold OOF) + Verifier v3 + Plausibility/Overlap Gate
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, '_ablation_v2')
os.makedirs(OUT_DIR, exist_ok=True)

import legend_detector as LD
import legend_verifier as LV

DEVICE = 0 if torch.cuda.is_available() else 'cpu'


def box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, ua + ub - inter)


def load_224_panels():
    items = []
    for fold in range(5):
        p = os.path.join(ROOT, '_compare', 'legend_folds', f'fold{fold}_val.txt')
        for line in open(p, encoding='utf-8'):
            img_p = line.strip()
            if not img_p:
                continue
            lbl_p = os.path.splitext(
                img_p.replace('\\images\\', '\\labels\\').replace('/images/', '/labels/')
            )[0] + '.txt'
            img = LV.read_image(img_p)
            h, w = img.shape[:2]
            gts = []
            if os.path.exists(lbl_p):
                for ln in open(lbl_p, encoding='utf-8'):
                    parts = ln.strip().split()
                    if len(parts) >= 5:
                        cx, cy, bw, bh = map(float, parts[1:5])
                        gts.append([
                            (cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h,
                        ])
            items.append({
                'fold': fold, 'path': img_p, 'name': os.path.basename(img_p),
                'w': w, 'h': h, 'gts': gts, 'is_pos': len(gts) > 0,
            })
    return items


def plausible(box, w, h):
    x0, y0, x1, y1 = box
    aw, ah = (x1 - x0) / max(w, 1), (y1 - y0) / max(h, 1)
    area = aw * ah
    return (0.02 <= area <= 0.45 and 0.3 <= aw / max(ah, 1e-6) <= 6.0
            and aw < 0.92 and ah < 0.92)


def score_predictions(items, preds_by_name):
    """Compute exact panel-level & box-level detection metrics on all 224 panels."""
    tp_box = fp_box = fn_box = 0
    pos_usable = 0
    pos_ious = []
    neg_fp_panels = 0
    neg_fp_boxes = 0
    n_pos = sum(1 for it in items if it['is_pos'])
    n_neg = sum(1 for it in items if not it['is_pos'])

    for it in items:
        preds = sorted(preds_by_name.get(it['name'], []), key=lambda x: -x['score'])
        gts = it['gts']
        if not gts:
            if preds:
                neg_fp_panels += 1
                neg_fp_boxes += len(preds)
                fp_box += len(preds)
            continue
        # Positive panel: best IoU for panel usability
        best_iou = 0.0
        for g in gts:
            for pr in preds:
                best_iou = max(best_iou, box_iou(g, pr['box']))
        pos_ious.append(best_iou)
        if best_iou >= 0.5:
            pos_usable += 1
        # Greedy box matching at IoU >= 0.5
        used = set()
        for pr in preds:
            best_j, best_v = -1, 0.0
            for j, g in enumerate(gts):
                if j in used:
                    continue
                v = box_iou(g, pr['box'])
                if v > best_v:
                    best_v, best_j = v, j
            if best_v >= 0.5 and best_j >= 0:
                tp_box += 1
                used.add(best_j)
            else:
                fp_box += 1
        fn_box += len(gts) - len(used)

    prec = tp_box / max(1, tp_box + fp_box)
    rec = tp_box / max(1, tp_box + fn_box)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        'n_pos_panels': n_pos,
        'n_neg_panels': n_neg,
        'tp': tp_box, 'fp': fp_box, 'fn': fn_box,
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1': round(f1, 4),
        'usable_pos_panels': pos_usable,
        'usable_pos_pct': round(100.0 * pos_usable / max(1, n_pos), 2),
        'mean_best_iou': round(float(np.mean(pos_ious)) if pos_ious else 0.0, 4),
        'neg_fp_panels': neg_fp_panels,
        'neg_fpr_pct': round(100.0 * neg_fp_panels / max(1, n_neg), 2),
        'neg_fp_boxes': neg_fp_boxes,
    }


def run_yolo_single(model, items, imgsz=512, conf=0.25):
    out = {}
    for it in items:
        img = LV.read_image(it['path'])
        res = model.predict(img, imgsz=imgsz, conf=conf, device=DEVICE, verbose=False)[0]
        boxes = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for b, s in zip(xyxy, confs):
                boxes.append({'box': [float(v) for v in b], 'score': float(s)})
        out[it['name']] = boxes
    return out


def main():
    t0 = time.time()
    items = load_224_panels()
    print(f'Loaded {len(items)} panels (pos={sum(x["is_pos"] for x in items)}, '
          f'neg={sum(not x["is_pos"] for x in items)}) on device={DEVICE}', flush=True)

    results = {}

    # 1. Zero-shot COCO YOLOv8n
    print('1. Zero-shot COCO YOLOv8n...', flush=True)
    m_coco = YOLO(os.path.join(ROOT, 'yolov8n.pt'))
    p_coco = run_yolo_single(m_coco, items, imgsz=512, conf=0.25)
    results['zero_shot_coco_yolov8n'] = score_predictions(items, p_coco)
    print('  ', results['zero_shot_coco_yolov8n'], flush=True)

    # 2. Zero-shot YOLO-World ("legend")
    print('2. Zero-shot YOLO-World ("legend", conf=0.02)...', flush=True)
    m_yw = YOLO(os.path.join(ROOT, 'yolov8s-worldv2.pt'))
    m_yw.set_classes(['legend'])
    p_yw = run_yolo_single(m_yw, items, imgsz=512, conf=0.02)
    results['zero_shot_yoloworld_legend'] = score_predictions(items, p_yw)
    print('  ', results['zero_shot_yoloworld_legend'], flush=True)

    # 2b. Zero-shot YOLO-World (multi-prompt)
    print('2b. Zero-shot YOLO-World (multi-prompt, conf=0.02)...', flush=True)
    m_yw2 = YOLO(os.path.join(ROOT, 'yolov8s-worldv2.pt'))
    m_yw2.set_classes(['legend', 'plot legend', 'chart legend', 'legend box'])
    p_yw2 = run_yolo_single(m_yw2, items, imgsz=512, conf=0.02)
    results['zero_shot_yoloworld_multiprompt'] = score_predictions(items, p_yw2)
    print('  ', results['zero_shot_yoloworld_multiprompt'], flush=True)

    # 3. Synthetic-only YOLOv8n
    syn_w = os.path.join(ROOT, '_compare', 'yolo_legend', 'runs', 'syn', 'weights', 'best.pt')
    if os.path.exists(syn_w):
        print('3. Synthetic-only YOLOv8n...', flush=True)
        m_syn = YOLO(syn_w)
        p_syn = run_yolo_single(m_syn, items, imgsz=512, conf=0.25)
        results['synthetic_only_yolov8n'] = score_predictions(items, p_syn)
        print('  ', results['synthetic_only_yolov8n'], flush=True)

    # 4. 5-fold paper-level OOF YOLOv8n (strictly unseen papers per fold!)
    print('4. 5-fold paper-level OOF YOLOv8n (unseen validation papers)...', flush=True)
    p_oof_raw = {}
    p_oof_c50 = {}
    p_oof_v1 = {}
    p_oof_v3_050 = {}
    p_oof_v3_070 = {}
    p_oof_v3_fullgate = {}

    for fold in range(5):
        fw = os.path.join(ROOT, '_compare', 'legend_folds', f'cv_fold{fold}', 'weights', 'best.pt')
        m_f = YOLO(fw)
        fold_items = [it for it in items if it['fold'] == fold]
        for it in fold_items:
            img = LV.read_image(it['path'])
            res = m_f.predict(img, imgsz=512, conf=0.25, device=DEVICE, verbose=False)[0]
            raw, c50, v1, v3_50, v3_70, fg = [], [], [], [], [], []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, s in zip(xyxy, confs):
                    box = [float(v) for v in b]
                    ent = {'box': box, 'score': float(s)}
                    raw.append(ent)
                    if s >= 0.50:
                        c50.append(ent)
                    ok1, _, _ = LD.verify_legend(img, box)
                    if ok1:
                        v1.append(ent)
                    ok3_50, sc3, vf3 = LV.verify(img, box, thr=0.50)
                    if ok3_50:
                        v3_50.append(ent)
                    ok3_70, _, _ = LV.verify(img, box, thr=0.70)
                    if ok3_70:
                        v3_70.append(ent)
                    # Full production gate (as in digitizer_v11: conf>=0.5, plausible, ver>=0.5, sample_frac>=0.5)
                    if (s >= 0.50 and plausible(box, it['w'], it['h'])
                            and sc3 >= 0.50 and float(vf3.get('sample_frac', 0) or 0) >= 0.50):
                        fg.append(ent)
            p_oof_raw[it['name']] = raw
            p_oof_c50[it['name']] = c50
            p_oof_v1[it['name']] = v1
            p_oof_v3_050[it['name']] = v3_50
            p_oof_v3_070[it['name']] = v3_70
            p_oof_v3_fullgate[it['name']] = fg

    results['oof_yolov8n_raw_c25'] = score_predictions(items, p_oof_raw)
    results['oof_yolov8n_c50'] = score_predictions(items, p_oof_c50)
    results['oof_yolov8n_plus_heuristic_v1'] = score_predictions(items, p_oof_v1)
    results['oof_yolov8n_plus_verifier_v3_t50'] = score_predictions(items, p_oof_v3_050)
    results['oof_yolov8n_plus_verifier_v3_t70'] = score_predictions(items, p_oof_v3_070)
    results['oof_yolov8n_plus_full_gate'] = score_predictions(items, p_oof_v3_fullgate)

    for k in ('oof_yolov8n_raw_c25', 'oof_yolov8n_c50', 'oof_yolov8n_plus_heuristic_v1',
              'oof_yolov8n_plus_verifier_v3_t50', 'oof_yolov8n_plus_verifier_v3_t70',
              'oof_yolov8n_plus_full_gate'):
        print(f'  {k:34s}:', results[k], flush=True)

    payload = {
        'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'dataset': '5-fold paper-level validation union (224 panels: 185 pos, 39 neg)',
        'results': results,
    }
    json.dump(payload, open(os.path.join(OUT_DIR, 'L2_detector_ablation.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print(f'Done in {payload["elapsed_s"]}s -> _ablation_v2/L2_detector_ablation.json', flush=True)


if __name__ == '__main__':
    main()
