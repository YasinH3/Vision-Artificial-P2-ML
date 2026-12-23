# Asignatura de Visión Artificial (URJC). Script de evaluación.
# @author Jose M. Buenaposada (josemiguel.buenaposada@urjc.es)
# @date 2025


import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics

from panel_ocr import paths
from panel_ocr.classifiers import ALL_CHARS, CLASSIFIERS
from panel_ocr.data import load_images_to_dict


def plot_confusion_matrix(cm, title='Confusion matrix', cmap=plt.colormaps['Blues'], labels=None):
    '''
    Given a confusion matrix in cm (np.array) it plots it in a fancy way.
    '''
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    tick_marks = np.arange(cm.shape[0])
    labels = labels or range(cm.shape[0])
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    ax = plt.gca()
    width = cm.shape[1]
    height = cm.shape[0]

    for x in range(width):
        for y in range(height):
            ax.annotate(str(cm[y, x]), xy=(x, y),
                        horizontalalignment='center',
                        verticalalignment='center')


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Trains and executes a given classifier for OCR over testing images')
    parser.add_argument(
        '--classifier', choices=list(CLASSIFIERS), default="lda_bayes",
        help='Classifier to use (default: lda_bayes)')
    parser.add_argument(
        '--train_path', default=paths.OCR_TRAIN,
        help='Select the training data dir')
    # Renamed from validation_path to test_path since we evaluate on the test set directly
    parser.add_argument(
        '--test_path', default=paths.OCR_TEST,
        help='Select the test data dir')

    args = parser.parse_args()

    description, classifier_class = CLASSIFIERS[args.classifier]
    ocr = classifier_class()
    print(f'[INFO] Using classifier: {description}')

    # 1) Cargar las imágenes de entrenamiento y sus etiquetas.
    # También habrá que extraer los vectores de características asociados (en la parte básica
    # umbralizar imágenes, pasar findContours y luego redimensionar)
    train_data = load_images_to_dict(args.train_path)

    # 2) Cargar datos de test y sus etiquetas
    # También habrá que extraer los vectores de características asociados (en la parte básica
    # umbralizar imágenes, pasar findContours y luego redimensionar)
    test_data = load_images_to_dict(args.test_path)
    gt_labels = ocr.get_labels_dict(test_data)

    # 3) Entrenar clasificador
    ocr.train(train_data)

    # 4) Ejecutar el clasificador sobre los datos de test
    predicted_labels = ocr.predict_dict(test_data)

    # 5) Evaluar los resultados
    accuracy = metrics.accuracy_score(gt_labels, predicted_labels)
    print("Accuracy = ", accuracy)

    # Métricas adicionales por clase
    unique_labels = sorted(set(gt_labels))
    target_names = [ALL_CHARS[i - 1] for i in unique_labels]

    print("\nClassification Report:")
    print(metrics.classification_report(gt_labels, predicted_labels,
                                        labels=unique_labels,
                                        target_names=target_names,
                                        zero_division=0))

    print("Macro F1    = ", metrics.f1_score(gt_labels, predicted_labels, average='macro', zero_division=0))
    print("Weighted F1 = ", metrics.f1_score(gt_labels, predicted_labels, average='weighted', zero_division=0))

    cm = metrics.confusion_matrix(gt_labels, predicted_labels)
    plot_confusion_matrix(cm=cm, title=f'Confusion matrix — {args.classifier}',
                          labels=target_names)
    plt.show()
