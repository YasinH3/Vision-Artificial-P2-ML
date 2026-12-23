"""
Full OCR pipeline for cropped highway panel images.
Developed and tuned in notebooks/pipeline_explorer.ipynb, then moved here as a class.
Steps:
  1. Grayscale
  2. Adaptive threshold (block size scales with estimated char height)
  3. Contour detection (RETR_CCOMP + hierarchy filter)
  4. Blue HSV mask (keeps contours inside the blue area of the panel)
  5. Size / aspect ratio filter
  6. Median height filter
  7. RANSAC line grouping
  8. Classification (ROI inverted before predict, since panel is white-on-blue)
"""


import cv2
import numpy as np
from sklearn.linear_model import RANSACRegressor


# Coefficients calibrated empirically across the test panels:
#   char height is roughly 10% of image height
#   char width is roughly 81.6% of char height
_CHAR_H_COEFF = 0.10
_CHAR_W_COEFF = 0.816


def _estimate_char_size(img_h, img_w):
    # Returns estimated (char_h, char_w) for a panel image of given size.
    # Used to make size thresholds adaptive instead of hardcoded pixel values.
    char_h = img_h * _CHAR_H_COEFF
    char_w = char_h * _CHAR_W_COEFF
    return char_h, char_w


class PanelReader:
    """Reads text from a cropped highway panel image."""

    # -- Step 2: adaptive threshold --
    C_PARAM = -4   # negative C keeps bright characters on dark background

    # -- Step 3b: blue HSV mask --
    BLUE_LOW     = np.array([95,  50,  40])
    BLUE_HIGH    = np.array([130, 255, 255])
    DILATE_RATIO = 0.2   # dilation = round(block_size * this)

    # -- Step 4: size / aspect ratio filter --
    HEIGHT_MIN_COEFF = 0.30
    HEIGHT_MAX_COEFF = 6.00   # raised from 2.5 — small panels have large chars relative to image
    WIDTH_MIN_COEFF  = 0.20
    WIDTH_MAX_COEFF  = 5.00
    ASPECT_MIN = 0.15
    ASPECT_MAX = 1.30   # W/M can reach ~1.2, small margin on top

    # -- Step 5: median height filter --
    MEDIAN_LO = 0.4
    MEDIAN_HI = 1.5
    CLAMP_LO  = 0.5   # clamp raw median so noisy tall boxes don't mess up the threshold
    CLAMP_HI  = 2.5

    # -- Step 6: RANSAC --
    SLOPE_LIMIT = 0.3    # roughly 17 degrees max tilt
    DIST_COEFF  = 0.35   # dist_thr = est_h * this
    MAX_TRIALS  = 100
    MAX_LINES   = 6
    MIN_INLIERS = 2      # some lines only have 2 chars (e.g. distance numbers)

    # colors for visualization, one per line
    _LINE_COLORS = [
        (0, 255, 0), (255, 0, 255), (0, 255, 255),
        (255, 255, 0), (255, 128, 0), (128, 0, 255),
    ]

    def __init__(self, classifier, random_state=0):
        # random_state fixes the RANSAC sampling so that results are reproducible
        self.classifier = classifier
        self.random_state = random_state

    # -- Public methods --

    def read(self, img):
        """Run the pipeline and return the recognized text as 'Line1+Line2+...'"""
        lines = self._pipeline(img)
        return self._classify(img, lines)

    def get_annotated_image(self, img):
        """Return a copy of img with bounding boxes, RANSAC lines and predicted chars drawn."""
        lines = self._pipeline(img)
        out = img.copy()

        for idx, line_boxes in enumerate(lines):
            color = self._LINE_COLORS[idx % len(self._LINE_COLORS)]
            centres = sorted(
                [(x + w // 2, y + h // 2) for x, y, w, h in line_boxes],
                key=lambda p: p[0],
            )
            # draw connectors between char centres (reading order)
            for i in range(len(centres) - 1):
                cv2.line(out, centres[i], centres[i + 1], (0, 255, 255), 1)
            # draw boxes and predicted label above each one
            for x, y, w, h in line_boxes:
                roi = self._get_roi(img, x, y, w, h)
                if roi is None:
                    continue
                char = self.classifier.label2char(self.classifier.predict(roi))
                cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 1)
                cv2.putText(out, char, (x, max(y - 3, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        return out

    # -- Internal pipeline --

    def _pipeline(self, img):
        """Steps 1-6. Returns list of lines, each a list of (x,y,w,h) sorted left-to-right."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        binary = self._threshold(gray)
        contours = self._find_contours(binary)
        masked = self._apply_hsv_mask(img, contours)
        candidates = self._filter_by_size(masked, gray.shape)
        filtered = self._filter_by_median(candidates, gray.shape)
        lines = self._ransac(filtered, gray.shape)
        return lines

    # Step 2
    def _threshold(self, gray):
        img_h, img_w = gray.shape
        est_h, _ = _estimate_char_size(img_h, img_w)
        # block size must be odd and at least 11
        block_size = max(11, (int(est_h) // 2) * 2 + 1)
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=block_size,
            C=self.C_PARAM,
        )

    # Step 3
    def _find_contours(self, binary):
        # RETR_CCOMP gives a two-level hierarchy.
        # After THRESH_BINARY_INV, characters appear as holes (level 1, hier[3] != -1).
        # Level 0 are outer contours (background/borders) which we skip.
        cnts, hier = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return []
        return [cnts[i] for i in range(len(cnts)) if hier[0][i][3] != -1]

    # Step 3b
    def _apply_hsv_mask(self, img, contours):
        """Keep only contours whose centre falls inside the blue area of the panel."""
        img_h, img_w = img.shape[:2]
        est_h, _ = _estimate_char_size(img_h, img_w)
        block_size = max(11, (int(est_h) // 2) * 2 + 1)
        cur_dilate = int(round(block_size * self.DILATE_RATIO))

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.BLUE_LOW, self.BLUE_HIGH)

        if cur_dilate > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (cur_dilate * 2 + 1, cur_dilate * 2 + 1)
            )
            mask = cv2.dilate(mask, kernel)

        # Note: this will also drop characters inside red/orange route number boxes.
        # That's an accepted tradeoff since the gain on the rest is much bigger.
        kept = []
        h_mask, w_mask = mask.shape
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2
            if 0 <= cy < h_mask and 0 <= cx < w_mask and mask[cy, cx] > 0:
                kept.append(cnt)
        return kept

    # Step 4
    def _filter_by_size(self, contours, img_shape):
        """Filter contours by width, height and aspect ratio. All bounds are adaptive."""
        ih, iw = img_shape
        est_h, est_w = _estimate_char_size(ih, iw)

        h_min = max(5, est_h * self.HEIGHT_MIN_COEFF)
        h_max = min(est_h * self.HEIGHT_MAX_COEFF, ih * 0.8)
        w_min = max(3, est_w * self.WIDTH_MIN_COEFF)
        w_max = min(est_w * self.WIDTH_MAX_COEFF, iw * 0.9)

        candidates = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            asp = w / float(h) if h > 0 else 0
            if (w_min < w < w_max and
                    h_min < h < h_max and
                    self.ASPECT_MIN <= asp <= self.ASPECT_MAX):
                candidates.append((x, y, w, h))
        return candidates

    # Step 5
    def _filter_by_median(self, candidates, img_shape):
        """Drop boxes that are too short or too tall relative to the median char height."""
        if not candidates:
            return []
        ih, iw = img_shape
        est_h, _ = _estimate_char_size(ih, iw)
        med_raw = float(np.median([b[3] for b in candidates]))
        # clamp the median so one big noisy box doesn't kill all real characters
        med = float(np.clip(med_raw, est_h * self.CLAMP_LO, est_h * self.CLAMP_HI))
        return [b for b in candidates if self.MEDIAN_LO * med <= b[3] <= self.MEDIAN_HI * med]

    # Step 6
    def _ransac(self, boxes, img_shape):
        """
        Iteratively fit horizontal lines to box centres using RANSAC.
        Each iteration finds one line, removes its inliers, and repeats.
        Lines are returned sorted top-to-bottom, boxes within each line left-to-right.
        """
        if not boxes:
            return []

        ih, iw = img_shape
        est_h, _ = _estimate_char_size(ih, iw)
        dist_thr = est_h * self.DIST_COEFF

        slope_limit = self.SLOPE_LIMIT

        def is_horizontal(estimator, X, y):
            return abs(estimator.coef_[0]) <= slope_limit

        remaining = list(boxes)
        lines = []

        for _ in range(self.MAX_LINES):
            if len(remaining) < self.MIN_INLIERS:
                break
            X = np.array([b[0] + b[2] / 2.0 for b in remaining]).reshape(-1, 1)
            Y = np.array([b[1] + b[3] / 2.0 for b in remaining])
            model = RANSACRegressor(
                residual_threshold=dist_thr,
                is_model_valid=is_horizontal,
                max_trials=self.MAX_TRIALS,
                random_state=self.random_state,
            )
            try:
                model.fit(X, Y)
                inliers = model.inlier_mask_
            except ValueError:
                break
            if np.sum(inliers) < self.MIN_INLIERS:
                break
            line = sorted(
                [remaining[i] for i, v in enumerate(inliers) if v],
                key=lambda b: b[0],
            )
            lines.append(line)
            remaining = [remaining[i] for i, v in enumerate(inliers) if not v]

        # sort top to bottom by average centre y
        lines.sort(key=lambda l: np.mean([b[1] + b[3] / 2.0 for b in l]))
        return lines

    # Step 7
    def _classify(self, img, lines):
        # Go through lines top-to-bottom, chars left-to-right within each line.
        # ROI is inverted because the panel is white-on-blue but the classifier
        # was trained on dark-on-white images.
        parts = []
        for line_boxes in lines:
            chars = ''
            for x, y, w, h in line_boxes:
                roi = self._get_roi(img, x, y, w, h)
                if roi is None:
                    continue
                label = self.classifier.predict(roi)
                chars += self.classifier.label2char(label)
            if chars:
                parts.append(chars)
        return '+'.join(parts)

    @staticmethod
    def _get_roi(img, x, y, w, h):
        # Extract ROI and invert: white-on-blue -> dark-on-white
        roi = img[y:y + h, x:x + w]
        return None if roi.size == 0 else cv2.bitwise_not(roi)
