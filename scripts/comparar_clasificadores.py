# Comparativa de los tres clasificadores OCR implementados.
# Genera un gráfico de barras con accuracy y Macro F1, y un gráfico de F1
# por clase para visualizar dónde falla cada sistema.
# @date 2025

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics

from panel_ocr import paths
from panel_ocr.classifiers import ALL_CHARS, CLASSIFIERS
from panel_ocr.data import load_images_to_dict


def evaluate_classifier(ocr, train_data, test_data):
    """
    Trains a classifier and returns accuracy, macro F1 and per-class F1.
    """
    gt_labels = ocr.get_labels_dict(test_data)
    ocr.train(train_data)
    predicted_labels = ocr.predict_dict(test_data)

    accuracy = metrics.accuracy_score(gt_labels, predicted_labels)
    macro_f1 = metrics.f1_score(gt_labels, predicted_labels, average='macro', zero_division=0)

    unique_labels = sorted(set(gt_labels))
    per_class_f1 = metrics.f1_score(gt_labels, predicted_labels,
                                     labels=unique_labels, average=None, zero_division=0)

    return accuracy, macro_f1, per_class_f1, unique_labels


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Compara los tres clasificadores OCR y guarda las gráficas')
    parser.add_argument('--train_path', default=paths.OCR_TRAIN,
                        help='Directorio de entrenamiento')
    parser.add_argument('--test_path', default=paths.OCR_TEST,
                        help='Directorio de test')
    args = parser.parse_args()

    paths.CLASSIFIERS_RESULTS.mkdir(parents=True, exist_ok=True)

    print('Cargando imágenes...')
    train_data = load_images_to_dict(args.train_path)
    test_data  = load_images_to_dict(args.test_path)

    results = {}
    for name, classifier_class in CLASSIFIERS.values():
        print(f'Evaluando: {name}...')
        acc, f1, per_class, labels = evaluate_classifier(classifier_class(), train_data, test_data)
        results[name] = {'accuracy': acc, 'macro_f1': f1,
                         'per_class_f1': per_class, 'labels': labels}
        print(f'  Accuracy = {acc:.4f}  |  Macro F1 = {f1:.4f}')

    # ── Gráfico 1: barras agrupadas de accuracy y Macro F1 ────────────────
    names    = list(results.keys())
    accuracy = [results[n]['accuracy'] for n in names]
    macro_f1 = [results[n]['macro_f1'] for n in names]

    x   = np.arange(len(names))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - w/2, accuracy, w, label='Accuracy', color='steelblue')
    bars2 = ax.bar(x + w/2, macro_f1, w, label='Macro F1', color='coral')

    ax.set_ylim(0.88, 1.0)
    ax.set_ylabel('Puntuación')
    ax.set_title('Comparativa de clasificadores — Accuracy y Macro F1')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    for bar in bars1:
        ax.annotate(f'{bar.get_height():.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords='offset points',
                    ha='center', fontsize=8)
    for bar in bars2:
        ax.annotate(f'{bar.get_height():.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords='offset points',
                    ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(paths.CLASSIFIERS_RESULTS / 'comparativa_accuracy_f1.png', dpi=150)
    print('Guardado: comparativa_accuracy_f1.png')

    # ── Gráfico 2: F1 por clase para los tres sistemas ────────────────────
    ref_labels  = results[names[0]]['labels']
    char_labels = [ALL_CHARS[i - 1] for i in ref_labels]

    fig, ax = plt.subplots(figsize=(18, 5))
    colors = ['steelblue', 'coral', 'seagreen']
    for (name, color) in zip(names, colors):
        ax.plot(char_labels, results[name]['per_class_f1'],
                marker='o', markersize=3, linewidth=1.2,
                label=name, color=color)

    ax.set_ylim(0.3, 1.05)
    ax.set_xlabel('Clase (carácter)')
    ax.set_ylabel('F1-score')
    ax.set_title('F1 por clase — comparativa de los tres clasificadores')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.xticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(paths.CLASSIFIERS_RESULTS / 'comparativa_f1_por_clase.png', dpi=150)
    print('Guardado: comparativa_f1_por_clase.png')
    plt.show()
