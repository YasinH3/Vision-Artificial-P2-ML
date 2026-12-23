"""Carga de imágenes de caracteres y de ficheros de ground truth."""

import os

import cv2


def load_images_to_dict(base_path):
    """
    Carga las imágenes desde el sistema de archivos a un diccionario.
    Cada subdirectorio representa una clase (carácter). Si un subdirectorio
    contiene a su vez subdirectorios (como min/ o may/), se desciende recursivamente.
    """
    data_dict = {}
    for char_dir in sorted(os.listdir(base_path)):
        char_path = os.path.join(base_path, char_dir)
        if not os.path.isdir(char_path):
            continue

        subdirs = [d for d in os.listdir(char_path)
                   if os.path.isdir(os.path.join(char_path, d))]
        if subdirs:
            data_dict.update(load_images_to_dict(char_path))
        else:
            images = []
            for img_file in sorted(os.listdir(char_path)):
                img = cv2.imread(os.path.join(char_path, img_file), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(img)
            if images:
                data_dict[char_dir] = images
    return data_dict


def load_panels_gt(panels_path):
    """Carga gt.txt, si existe. Devuelve un dict {nombre de imagen: texto}."""
    gt = {}
    gt_path = os.path.join(panels_path, 'gt.txt')
    if os.path.exists(gt_path):
        with open(gt_path) as f:
            for line in f:
                parts = line.strip().split(';')
                if len(parts) >= 8:
                    gt[parts[0]] = parts[7]
    return gt
