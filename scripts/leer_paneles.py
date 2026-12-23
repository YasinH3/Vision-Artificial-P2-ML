"""Lee el texto de paneles ya recortados y guarda resultado.txt (Ejercicio 3)."""

import argparse
import glob
import os

import cv2

from panel_ocr import paths
from panel_ocr.classifiers import PcaSvmClassifier
from panel_ocr.data import load_images_to_dict, load_panels_gt
from panel_ocr.panel_reader import PanelReader


def build_annotated(reader, img, gt_text, text):
    """
    Devuelve la imagen anotada con cajas de caracteres, líneas RANSAC,
    el texto reconocido (blanco) y el ground truth (cian) si está disponible.
    """
    annotated = reader.get_annotated_image(img)
    H, W = annotated.shape[:2]

    # Banner oscuro en la parte superior para mejorar legibilidad del texto
    banner = annotated.copy()
    cv2.rectangle(banner, (0, 0), (W, 48), (20, 20, 20), -1)
    annotated = cv2.addWeighted(annotated, 0.3, banner, 0.7, 0)

    cv2.putText(annotated, f'OCR: {text}',
                (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if gt_text:
        cv2.putText(annotated, f' GT: {gt_text}',
                    (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

    return annotated


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Lee el texto de un conjunto de paneles recortados')
    parser.add_argument(
        '--train_path', default=paths.OCR_TRAIN,
        help='Select the training data dir')
    parser.add_argument(
        '--test_path', default=paths.OCR_PANELS,
        help='Select the testing data dir')
    parser.add_argument(
        '--output_dir', default=paths.PANELS_RESULTS,
        help='Directorio de salida')
    parser.add_argument(
        '--visualize_ocr', default=False, action='store_true',
        help='Muestra cada panel anotado. Pulsa cualquier tecla para avanzar, ESC para saltar.')

    args = parser.parse_args()

    # Load training data
    print('[INFO] Cargando datos de entrenamiento...')
    train_data = load_images_to_dict(args.train_path)

    # Create the OCR classifier
    print('[INFO] Entrenando clasificador PCA + SVM...')
    ocr = PcaSvmClassifier()
    ocr.train(train_data)
    print('[INFO] Clasificador listo.')

    reader = PanelReader(classifier=ocr)

    # Load testing data
    gt = load_panels_gt(args.test_path)
    all_pngs = sorted(glob.glob(os.path.join(args.test_path, '*.png')))
    test_images = [p for p in all_pngs if os.path.basename(p) in gt or not gt]
    print(f'[INFO] {len(test_images)} imágenes de panel en {args.test_path}')

    out_dir = os.path.join(args.output_dir, 'imgs')
    os.makedirs(out_dir, exist_ok=True)

    # Evaluate OCR over road panels
    result_lines = []

    for img_path in test_images:
        fname = os.path.basename(img_path)
        img = cv2.imread(img_path)

        if img is None:
            print(f'[WARN] No se pudo leer {img_path}, omitiendo.')
            continue

        H, W = img.shape[:2]
        text = reader.read(img)
        gt_text = gt.get(fname, '')

        # Guardar imagen anotada para inspección posterior
        annotated = build_annotated(reader, img, gt_text, text)
        cv2.imwrite(os.path.join(out_dir, fname), annotated)

        # Formato de salida requerido por el enunciado
        result_lines.append(f'{fname};0;0;{W};{H};1;1.0;{text}')
        print(f'  {fname} -> {text}')

        if args.visualize_ocr:
            cv2.imshow('Panel OCR', annotated)
            if cv2.waitKey(0) == 27:
                args.visualize_ocr = False
                cv2.destroyAllWindows()

    if args.visualize_ocr:
        cv2.destroyAllWindows()

    # Escribir resultado.txt
    result_txt = os.path.join(args.output_dir, 'resultado.txt')
    with open(result_txt, 'w') as f:
        f.write('\n'.join(result_lines) + '\n')

    print(f'\n[INFO] Resultados en: {result_txt}')
    print('[INFO] Para evaluar: python scripts/evaluar_paneles.py')
    print('[INFO] Para visualizar panel a panel: python scripts/leer_paneles.py --visualize_ocr')
