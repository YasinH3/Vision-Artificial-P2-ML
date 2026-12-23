# Factual statistics about the data/ocr_panels images.
# No detection pipeline, no speculation — only what can be measured directly.
#
# Usage: python scripts/analizar_paneles.py [--panels_path data/ocr_panels]

import argparse
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from panel_ocr import paths
from panel_ocr.data import load_panels_gt


def run_analysis(panels_path):
    gt = load_panels_gt(panels_path)
    fnames = sorted([f for f in os.listdir(panels_path)
                     if f.endswith('.png') and f in gt])
    print(f"\nPanel images with GT: {len(fnames)}")

    # ── Collect raw image stats ───────────────────────────────────────────
    widths, heights, aspect_ratios = [], [], []
    gray_means, gray_stds = [], []
    blue_fractions = []        # fraction of pixels in HSV blue range
    gt_char_counts = []        # number of characters in GT string (excl. '+')
    gt_line_counts = []        # number of lines ('+' separators + 1)

    BLUE_LOW  = np.array([95,  80,  40])
    BLUE_HIGH = np.array([130, 255, 255])

    for fname in fnames:
        img = cv2.imread(os.path.join(panels_path, fname))
        if img is None:
            continue

        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
        aspect_ratios.append(w / h)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_means.append(gray.mean())
        gray_stds.append(gray.std())

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
        blue_fractions.append(mask.astype(bool).mean())

        gt_text = gt[fname]
        gt_line_counts.append(gt_text.count('+') + 1)
        gt_char_counts.append(len(gt_text.replace('+', '')))

    widths        = np.array(widths)
    heights       = np.array(heights)
    aspect_ratios = np.array(aspect_ratios)
    gray_means    = np.array(gray_means)
    gray_stds     = np.array(gray_stds)
    blue_fractions= np.array(blue_fractions)
    gt_char_counts= np.array(gt_char_counts)
    gt_line_counts= np.array(gt_line_counts)

    # ── Print stats ───────────────────────────────────────────────────────
    def stats(label, arr):
        print(f"  {label}:")
        print(f"    min={arr.min():.1f}  max={arr.max():.1f}  "
              f"mean={arr.mean():.1f}  median={np.median(arr):.1f}  "
              f"p25={np.percentile(arr,25):.1f}  p75={np.percentile(arr,75):.1f}")

    print("\n=== IMAGE DIMENSIONS ===")
    stats("Width  (px)", widths)
    stats("Height (px)", heights)
    stats("Aspect ratio (w/h)", aspect_ratios)

    print("\n  Width distribution:")
    for lo, hi in [(0,150),(150,200),(200,250),(250,300),(300,350),(350,400),(400,9999)]:
        n = ((widths >= lo) & (widths < hi)).sum()
        bar = '█' * n
        print(f"    {lo:>4}-{hi:<4}: {n:>2}  {bar}")

    print("\n  Height distribution:")
    for lo, hi in [(0,100),(100,150),(150,200),(200,250),(250,300),(300,9999)]:
        n = ((heights >= lo) & (heights < hi)).sum()
        bar = '█' * n
        print(f"    {lo:>4}-{hi:<4}: {n:>2}  {bar}")

    print("\n=== PIXEL INTENSITY (grayscale) ===")
    stats("Per-image mean", gray_means)
    stats("Per-image std ", gray_stds)
    print(f"\n  Images with mean < 80  (dark panels): "
          f"{(gray_means < 80).sum()}")
    print(f"  Images with mean 80-128:              "
          f"{((gray_means >= 80) & (gray_means < 128)).sum()}")
    print(f"  Images with mean >= 128 (bright):     "
          f"{(gray_means >= 128).sum()}")

    print("\n=== BLUE COVERAGE (HSV mask 95-130 hue) ===")
    stats("Blue pixel fraction", blue_fractions * 100)
    print(f"\n  Images with <10% blue:  {(blue_fractions < 0.10).sum()}  "
          f"← likely no clear panel region")
    print(f"  Images with 10-40% blue: {((blue_fractions >= 0.10) & (blue_fractions < 0.40)).sum()}")
    print(f"  Images with >40% blue:  {(blue_fractions >= 0.40).sum()}")

    print("\n=== GROUND TRUTH TEXT ===")
    stats("Characters per panel (excl. '+')", gt_char_counts)
    stats("Lines per panel", gt_line_counts)

    print("\n  Line count distribution:")
    for n in range(1, 7):
        count = (gt_line_counts == n).sum()
        bar = '█' * count
        print(f"    {n} lines: {count:>2}  {bar}")

    print("\n  Per-panel detail (sorted by width):")
    panel_data = sorted(zip(widths, heights, blue_fractions, gt_line_counts,
                            gt_char_counts, fnames),
                        key=lambda x: x[0])
    print(f"  {'File':<18} {'W':>4} {'H':>4} {'Blue%':>6} {'Lines':>6} {'Chars':>6}  GT")
    print("  " + "-" * 90)
    for w, h, bf, lc, cc, fn in panel_data:
        print(f"  {fn:<18} {w:>4} {h:>4} {bf*100:>5.0f}% {lc:>6} {cc:>6}  {gt[fn]}")

    # ── Plots ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    axes[0][0].hist(widths, bins=20, color='steelblue', edgecolor='white')
    axes[0][0].axvline(np.median(widths), color='red', linestyle='--',
                       label=f'median={np.median(widths):.0f}px')
    axes[0][0].axvline(np.mean(widths), color='orange', linestyle='--',
                       label=f'mean={np.mean(widths):.0f}px')
    axes[0][0].set_title('Width distribution')
    axes[0][0].set_xlabel('Width (px)'); axes[0][0].legend()

    axes[0][1].hist(heights, bins=20, color='steelblue', edgecolor='white')
    axes[0][1].axvline(np.median(heights), color='red', linestyle='--',
                       label=f'median={np.median(heights):.0f}px')
    axes[0][1].set_title('Height distribution')
    axes[0][1].set_xlabel('Height (px)'); axes[0][1].legend()

    axes[0][2].scatter(widths, heights, alpha=0.6, color='steelblue')
    axes[0][2].set_title('Width vs Height')
    axes[0][2].set_xlabel('Width (px)'); axes[0][2].set_ylabel('Height (px)')

    axes[1][0].hist(gray_means, bins=20, color='coral', edgecolor='white')
    axes[1][0].set_title('Per-image grayscale mean')
    axes[1][0].set_xlabel('Mean pixel value (0=black, 255=white)')

    axes[1][1].hist(blue_fractions * 100, bins=20, color='royalblue', edgecolor='white')
    axes[1][1].set_title('Blue pixel coverage (HSV mask)')
    axes[1][1].set_xlabel('% of pixels in blue HSV range')

    axes[1][2].scatter(widths, blue_fractions * 100, alpha=0.6, color='royalblue')
    axes[1][2].set_title('Width vs Blue coverage')
    axes[1][2].set_xlabel('Width (px)'); axes[1][2].set_ylabel('Blue coverage (%)')

    plt.tight_layout()
    paths.PANELS_RESULTS.mkdir(parents=True, exist_ok=True)
    out_png = paths.PANELS_RESULTS / 'panel_analysis.png'
    plt.savefig(out_png, dpi=150)
    print(f"\nPlot saved to: {out_png}")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--panels_path',
                        default=paths.OCR_PANELS)
    args = parser.parse_args()
    run_analysis(args.panels_path)
