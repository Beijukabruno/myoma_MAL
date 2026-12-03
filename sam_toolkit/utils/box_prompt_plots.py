"""Figure helper for box_prompt_eval: source+box | prediction | GT | overlay."""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)


def _contours(mask):
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255,
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def save_comparison_figure(image_rgb, box, pred_mask, gt_mask, title, path):
    with_box, with_pred, with_gt, combined = (image_rgb.copy() for _ in range(4))
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(with_box, (x1, y1), (x2, y2), BLUE, 2)
    cv2.drawContours(with_pred, _contours(pred_mask), -1, RED, 2)
    cv2.drawContours(with_gt, _contours(gt_mask), -1, GREEN, 2)
    cv2.drawContours(combined, _contours(pred_mask), -1, RED, 2)
    cv2.drawContours(combined, _contours(gt_mask), -1, GREEN, 2)

    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(title, fontsize=16)
    for ax, img, name in zip(axs, (with_box, with_pred, with_gt, combined),
                             ("Source + box", "Prediction (red)", "Ground truth (green)", "Overlay")):
        ax.imshow(img)
        ax.set_title(name)
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
