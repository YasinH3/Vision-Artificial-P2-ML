from .base import ALL_CHARS, OCRClassifier
from .knn import KnnClassifier
from .lda_bayes import LdaNormalBayesClassifier
from .pca_svm import PcaSvmClassifier

# Nombre en línea de comandos -> (descripción, clase)
CLASSIFIERS = {
    "lda_bayes": ("LDA + Bayes Gaussiano", LdaNormalBayesClassifier),
    "knn": ("LDA + KNN", KnnClassifier),
    "pca_svm": ("PCA + SVM", PcaSvmClassifier),
}

__all__ = ["ALL_CHARS", "CLASSIFIERS", "OCRClassifier", "KnnClassifier",
           "LdaNormalBayesClassifier", "PcaSvmClassifier"]
