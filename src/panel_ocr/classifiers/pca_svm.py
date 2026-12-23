from sklearn.decomposition import PCA
from sklearn.svm import SVC

from .base import OCRClassifier


class PcaSvmClassifier(OCRClassifier):
    """
    PCA projection and a Support Vector Machine with RBF kernel.

    Unlike LDA, PCA is unsupervised: it finds the directions of maximum variance
    regardless of class labels, which makes for an interesting comparison
    against the supervised LDA projection used in the base system.
    """

    def __init__(self, ocr_char_size=(25, 25), n_components=61):
        # n_components=61 matches the number of LDA dimensions (n_classes - 1)
        # for a fair comparison of the two reduction methods
        super().__init__(PCA(n_components=n_components),
                         SVC(kernel='rbf', C=10, gamma='scale'), ocr_char_size)
