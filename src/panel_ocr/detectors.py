"""
Detectores de paneles azules basados en MSER (Práctica 1).

Los tres detectores comparten la extracción y puntuación de candidatos y solo
se diferencian en cómo filtran las detecciones repetidas (método `_select`).
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np


class _DetectorMSER:
    """Extrae regiones MSER y las puntúa según su parecido con un panel azul ideal."""

    BLUE_LOW = np.array([100, 150, 50])
    BLUE_HIGH = np.array([150, 255, 255])
    IOU_THRESHOLD = 0.3

    def __init__(self, img, score_threshold=0.7, mask_h=40, mask_w=80):
        self.img = img
        self.score_threshold = score_threshold
        self.mask_h, self.mask_w = mask_h, mask_w

        self.mser = cv2.MSER_create(delta=5, min_area=700, max_area=500_000, max_variation=0.2)
        self.gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Máscara ideal: interior azul (1) con un borde de 2 px (0)
        self.ideal = np.ones((self.mask_h, self.mask_w), dtype=np.float32)
        self.ideal[:2, :] = self.ideal[-2:, :] = self.ideal[:, :2] = self.ideal[:, -2:] = 0

        self.coordinates, self.imgFinal = self.detect()

    def _blue_mask(self, region_bgr):
        hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
        return (cv2.inRange(hsv, self.BLUE_LOW, self.BLUE_HIGH) > 0).astype(np.float32)

    def _correlation_score(self, region_bgr):
        """F1 entre la máscara azul de la región y la máscara ideal."""
        resized = cv2.resize(region_bgr, (self.mask_w, self.mask_h))
        M = self._blue_mask(resized)

        TP = np.sum(M * self.ideal)
        sum_I = np.sum(self.ideal)
        sum_M = np.sum(M)

        recall = TP / sum_I if sum_I > 0 else 0.0
        precision = TP / sum_M if sum_M > 0 else 0.0
        return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    @staticmethod
    def _iou(r1, r2):
        xl = max(r1[0], r2[0])
        xr = min(r1[0] + r1[2], r2[0] + r2[2])
        yt = max(r1[1], r2[1])
        yb = min(r1[1] + r1[3], r2[1] + r2[3])
        if xr < xl or yb < yt:
            return 0.0
        inter = (xr - xl) * (yb - yt)
        return inter / float(r1[2] * r1[3] + r2[2] * r2[3] - inter)

    @staticmethod
    def _is_inside(inner, outer):
        return (outer[0] <= inner[0] and outer[1] <= inner[1] and
                outer[0] + outer[2] >= inner[0] + inner[2] and
                outer[1] + outer[3] >= inner[1] + inner[3])

    def _suppress_overlaps(self, scored_rects):
        """Se queda con el rectángulo de mayor score de cada grupo solapado."""
        kept = []
        for rect, score in sorted(scored_rects, key=lambda x: x[1], reverse=True):
            if all(self._iou(rect, k[0]) < self.IOU_THRESHOLD for k in kept):
                kept.append((rect, score))
        return kept

    def _remove_contained(self, scored_rects):
        """Descarta los rectángulos contenidos por completo en otro."""
        return [r1 for i, r1 in enumerate(scored_rects)
                if not any(i != j and self._is_inside(r1[0], r2[0])
                           for j, r2 in enumerate(scored_rects))]

    def _select(self, scored_rects):
        """Filtra los candidatos [([x, y, w, h], score), ...]."""
        raise NotImplementedError

    def _candidates(self, p_W, p_H):
        H, W = self.img.shape[:2]
        regions, _ = self.mser.detectRegions(self.gray)

        scored_rects = []
        for r in regions:
            x, y, w, h = cv2.boundingRect(r)
            if not (0.5 <= w / h <= 3.5):
                continue

            # Margen alrededor de la región para incluir el borde del panel
            dx, dy = int(w * p_W), int(h * p_H)
            x2, y2 = max(0, x - dx), max(0, y - dy)
            w2, h2 = min(W - x2, w + 2 * dx), min(H - y2, h + 2 * dy)

            region = self.img[y2:y2 + h2, x2:x2 + w2]
            if region.size == 0:
                continue

            score = self._correlation_score(region)
            if score >= self.score_threshold:
                scored_rects.append(([x2, y2, w2, h2], score))
        return scored_rects

    def detect(self, p_W=0.05, p_H=0.05):
        """Devuelve ([[x1, x2, y1, y2], ...], imagen anotada)."""
        final_coords = []
        img_res = self.img.copy()
        for (x, y, w, h), sc in self._select(self._candidates(p_W, p_H)):
            cv2.rectangle(img_res, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img_res, f"{sc:.2f}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            final_coords.append([x, x + w, y, y + h])
        return final_coords, img_res

    def get_coordinates(self):
        return self.coordinates

    def get_imgFinal(self):
        return self.imgFinal

    def visualize(self):
        plt.figure(figsize=(10, 6))
        plt.imshow(cv2.cvtColor(self.imgFinal, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()


class DetectorBasico_ConRepetidos(_DetectorMSER):
    """Devuelve todos los candidatos, incluidos los repetidos."""

    def _select(self, scored_rects):
        return scored_rects


class DetectorBasico_SinRepetidos(_DetectorMSER):
    """Elimina los candidatos solapados."""

    def _select(self, scored_rects):
        return self._suppress_overlaps(scored_rects)


class DetectorSeniales_Final(_DetectorMSER):
    """Elimina los candidatos solapados y los contenidos en otros."""

    def _select(self, scored_rects):
        return self._remove_contained(self._suppress_overlaps(scored_rects))


DETECTORES = {
    cls.__name__: cls
    for cls in (DetectorSeniales_Final, DetectorBasico_SinRepetidos, DetectorBasico_ConRepetidos)
}
