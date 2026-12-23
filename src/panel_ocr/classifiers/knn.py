from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier

from .base import OCRClassifier


class KnnClassifier(OCRClassifier):
    """
    LDA projection and K-Nearest Neighbours classifier.

    Keeps the same LDA projection as the base system to isolate the effect
    of swapping Gaussian Bayes for a non-parametric classifier.
    """

    def __init__(self, ocr_char_size=(25, 25), n_neighbors=5):
        super().__init__(LinearDiscriminantAnalysis(),
                         KNeighborsClassifier(n_neighbors=n_neighbors), ocr_char_size)
