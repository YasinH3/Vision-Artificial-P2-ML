"""Pipeline completo: detecta los paneles en imágenes de carretera y lee su texto (Ejercicio 4)."""

import argparse
import glob
import os

import cv2

from panel_ocr import paths
from panel_ocr.classifiers import PcaSvmClassifier
from panel_ocr.data import load_images_to_dict
from panel_ocr.detectors import DETECTORES
from panel_ocr.panel_reader import PanelReader


def overlay_ocr_on_panel(full_img, annotated_crop, x1, y1, x2, y2):
    # copies the annotated crop back into the full image at the panel position
    h, w = full_img.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    crop_h = cy2 - cy1
    crop_w = cx2 - cx1
    if annotated_crop.shape[0] >= crop_h and annotated_crop.shape[1] >= crop_w:
        full_img[cy1:cy2, cx1:cx2] = annotated_crop[:crop_h, :crop_w]


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Detecta paneles en imágenes de carretera y lee su texto')
    parser.add_argument(
        '--detector', choices=list(DETECTORES), default="DetectorSeniales_Final",
        help='Detector string name')
    parser.add_argument(
        '--test_path', default=paths.DETECTION_TEST,
        help='Select the testing data dir')
    parser.add_argument(
        '--output_dir', default=paths.DETECTION_RESULTS,
        help='Directorio de salida')
    parser.add_argument(
        '--train_path_ocr', default=paths.OCR_TRAIN,
        help='Path to OCR training images')
    parser.add_argument(
        '--visualize_ocr', default=False, action='store_true',
        help='Muestra los paneles detectados con caracteres y texto reconocido. '
             'Pulsa cualquier tecla para avanzar, ESC para saltar el resto.')

    args = parser.parse_args()

    # train OCR classifier before the main loop
    print('[INFO] Cargando datos de entrenamiento OCR...')
    train_data_ocr = load_images_to_dict(args.train_path_ocr)
    print('[INFO] Entrenando clasificador PCA + SVM...')
    ocr_clf = PcaSvmClassifier()
    ocr_clf.train(train_data_ocr)
    print('[INFO] Clasificador listo.')
    reader = PanelReader(classifier=ocr_clf)

    Detector = DETECTORES[args.detector]
    print(f"[INFO] Usando detector: '{args.detector}'")

    out_dir = os.path.join(args.output_dir, "imgs")
    os.makedirs(out_dir, exist_ok=True)
    result_lines = []

    test_images = sorted(glob.glob(os.path.join(args.test_path, "*.png")))
    print(f"[INFO] {len(test_images)} imágenes de test encontradas")

    for img_path in test_images:
        fname = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] No se pudo leer {img_path}")
            continue

        detector = Detector(img)
        coords = detector.get_coordinates()  # [x1, x2, y1, y2] per panel

        img_out = img.copy()
        score = 1.0

        for (x1, x2, y1, y2) in coords:
            cv2.rectangle(img_out, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img_out, f"{score:.2f}", (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            # crop the panel and run OCR on it
            panel_crop = img[y1:y2, x1:x2]
            if panel_crop.size == 0:
                ocr_text = ''
            else:
                ocr_text = reader.read(panel_crop)

                if args.visualize_ocr:
                    annotated_crop = reader.get_annotated_image(panel_crop)
                    overlay_ocr_on_panel(img_out, annotated_crop, x1, y1, x2, y2)

            result_lines.append(f"{fname};{x1};{y1};{x2};{y2};1;{score:.1f};{ocr_text}")
            print(f"  {fname} [{x1},{y1},{x2},{y2}] -> '{ocr_text}'")

        cv2.imwrite(os.path.join(out_dir, fname), img_out)

        if args.visualize_ocr:
            hint = img_out.copy()
            cv2.putText(hint, 'Pulsa cualquier tecla para continuar  |  ESC para salir',
                        (10, hint.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow('Panel OCR', hint)
            if cv2.waitKey(0) == 27:
                args.visualize_ocr = False
                cv2.destroyAllWindows()

    if args.visualize_ocr:
        cv2.destroyAllWindows()

    result_txt = os.path.join(args.output_dir, "resultado.txt")
    with open(result_txt, 'w') as f:
        f.write("\n".join(result_lines) + "\n")

    print(f"\n[INFO] resultado.txt guardado en {result_txt}")
    print(f"[INFO] Imágenes guardadas en {out_dir}/")
    print(f"[INFO] Total detecciones: {len(result_lines)}")
    print("[INFO] Para visualizar: python scripts/leer_carretera.py --visualize_ocr")
