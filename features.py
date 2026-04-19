import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from mahotas.features import haralick

def extract_glcm(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, [1], [0], 256, symmetric=True, normed=True)

    return np.array([
        graycoprops(glcm, 'contrast')[0][0],
        graycoprops(glcm, 'correlation')[0][0],
        graycoprops(glcm, 'energy')[0][0],
        graycoprops(glcm, 'homogeneity')[0][0]
    ])

def extract_haralick(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return haralick(gray).mean(axis=0)

def extract_bitdesc(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    return hist

def extract_features(image, method="all"):
    if method == "glcm":
        return extract_glcm(image)
    elif method == "haralick":
        return extract_haralick(image)
    elif method == "bit":
        return extract_bitdesc(image)
    else:
        return np.concatenate([
            extract_glcm(image),
            extract_haralick(image),
            extract_bitdesc(image)
        ])