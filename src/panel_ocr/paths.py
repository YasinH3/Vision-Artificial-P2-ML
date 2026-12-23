"""Rutas por defecto del proyecto, relativas a la raíz del repositorio."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
DETECTION_TRAIN = DATA_DIR / "detection" / "train"
DETECTION_TEST = DATA_DIR / "detection" / "test"
DETECTION_REFERENCE = DATA_DIR / "detection" / "resultado_jmbuena_road_panels.txt"
OCR_TRAIN = DATA_DIR / "ocr" / "train"
OCR_TEST = DATA_DIR / "ocr" / "test"
OCR_PANELS = DATA_DIR / "ocr_panels"

RESULTS_DIR = ROOT / "results"
DETECTION_RESULTS = RESULTS_DIR / "detection"
PANELS_RESULTS = RESULTS_DIR / "ocr_panels"
CLASSIFIERS_RESULTS = RESULTS_DIR / "classifiers"
