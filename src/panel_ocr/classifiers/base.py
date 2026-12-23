# @brief OCRClassifier
# @author Jose M. Buenaposada (josemiguel.buenaposada@urjc.es)
# @date 2025
#
# Clase base original de la asignatura, ampliada con el preprocesamiento, el
# entrenamiento y la predicción comunes a todos los clasificadores.

import string

import cv2
import numpy as np

ALL_CHARS = string.digits + string.ascii_letters


class OCRClassifier:
    """
    Classifier for Optical Character Recognition.

    Subclasses set `self.reducer` (dimensionality reduction) and
    `self.classifier`, both following the scikit-learn API.
    """

    def __init__(self, reducer, classifier, ocr_char_size=(25, 25)):
        self.reducer = reducer
        self.classifier = classifier
        self.ocr_char_size = ocr_char_size

    def char2label(self, c):
        return ALL_CHARS.find(c) + 1

    def label2char(self, label):
        return ALL_CHARS[label - 1]

    def preProcessImg(self, img):
        """
        Preprocesses a character image: binarisation, contour-based ROI extraction
        and flattening to a fixed-size feature vector.

        :img Grayscale or BGR image of a single character
        :return 1D float32 array of length ocr_char_size[0] * ocr_char_size[1]
        """
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Adaptive threshold to separate character from background under variable lighting
        binary = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        # Find the largest contour and crop to its bounding box to centre the character
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            roi = binary[y:y + h, x:x + w]
        else:
            roi = binary

        roi_resized = cv2.resize(roi, self.ocr_char_size, interpolation=cv2.INTER_AREA)
        return roi_resized.flatten().astype(np.float32)

    def train(self, images_dict):
        """
        Trains the reducer and the classifier.

        :images_dict dictionary {character: list of images of that character}
        :return (projected samples, labels)
        """
        X = []
        y = []
        for char_key, img_list in images_dict.items():
            label = self.char2label(char_key)
            for img in img_list:
                X.append(self.preProcessImg(img))
                y.append(label)

        X = np.array(X, dtype=np.float32)
        labels = np.array(y, dtype=np.int32)

        # Unsupervised reducers such as PCA ignore the labels
        samples = self.reducer.fit_transform(X, labels)
        self.classifier.fit(samples, labels)
        return samples, labels

    def predict(self, img):
        """Returns the label of a single, already cropped, character image."""
        features = self.preProcessImg(img).reshape(1, -1)
        return int(self.classifier.predict(self.reducer.transform(features))[0])

    def get_labels_dict(self, images_dict):
        return [self.char2label(key) for key in images_dict for _ in images_dict[key]]

    def predict_dict(self, images_dict):
        return [self.predict(img) for key in images_dict for img in images_dict[key]]
