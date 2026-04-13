import json
import os

import numpy as np
from PIL import Image


def compute_binary_metrics(pred_mask, gt_mask):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    tp = np.logical_and(pred, gt).sum(dtype=np.float64)
    tn = np.logical_and(~pred, ~gt).sum(dtype=np.float64)
    fp = np.logical_and(pred, ~gt).sum(dtype=np.float64)
    fn = np.logical_and(~pred, gt).sum(dtype=np.float64)

    iou_fg = tp / (tp + fp + fn + 1e-8)
    dice_fg = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
    recall_fg = tp / (tp + fn + 1e-8)
    iou_bg = tn / (tn + fp + fn + 1e-8)
    recall_bg = tn / (tn + fp + 1e-8)

    return {
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'IoU': iou_fg,
        'Dice': dice_fg,
        'Recall': recall_fg,
        'mIoU': (iou_fg + iou_bg) / 2.0,
        'mACC': (recall_fg + recall_bg) / 2.0,
    }


def aggregate_binary_metrics(records):
    if not records:
        raise ValueError('No metric records to aggregate.')

    totals = {'tp': 0.0, 'tn': 0.0, 'fp': 0.0, 'fn': 0.0}
    for record in records:
        for key in totals:
            totals[key] += record[key]

    tp = totals['tp']
    tn = totals['tn']
    fp = totals['fp']
    fn = totals['fn']
    iou_fg = tp / (tp + fp + fn + 1e-8)
    dice_fg = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
    recall_fg = tp / (tp + fn + 1e-8)
    iou_bg = tn / (tn + fp + fn + 1e-8)
    recall_bg = tn / (tn + fp + 1e-8)

    return {
        'IoU': float(iou_fg),
        'Dice': float(dice_fg),
        'Recall': float(recall_fg),
        'mIoU': float((iou_fg + iou_bg) / 2.0),
        'mACC': float((recall_fg + recall_bg) / 2.0),
        'num_samples': len(records),
    }


def save_binary_mask(mask, output_path):
    parent = os.path.dirname(output_path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    Image.fromarray(mask.astype(np.uint8) * 255, mode='L').save(output_path)


def write_metrics_json(output_path, payload):
    parent = os.path.dirname(output_path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
