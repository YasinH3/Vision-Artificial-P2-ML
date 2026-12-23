from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB

from .base import OCRClassifier


class LdaNormalBayesClassifier(OCRClassifier):
    """Base system: LDA projection and Gaussian naive Bayes classifier."""

    def __init__(self, ocr_char_size=(25, 25)):
        super().__init__(LinearDiscriminantAnalysis(), GaussianNB(), ocr_char_size)
