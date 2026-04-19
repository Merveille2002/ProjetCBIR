import numpy as np
import os
import cv2
from scipy.spatial.distance import euclidean, canberra, cosine
from features import extract_features

def get_distance(a, b, method):
    if method == "euclidean":
        return euclidean(a, b)
    elif method == "canberra":
        return canberra(a, b)
    elif method == "cosine":
        return cosine(a, b)

def search(query_image, dataset_path, model, top_k=5, method="euclidean", descriptor="all"):

    query_features = extract_features(query_image, "all")

    X = np.load("features/X.npy")
    y = np.load("features/y.npy")

    predicted_class = model.predict([query_features])[0]

    distances = []

    for i in range(len(X)):
        if y[i] == predicted_class:
            dist = get_distance(query_features, X[i], method)
            distances.append((i, dist))

    distances = sorted(distances, key=lambda x: x[1])

    results = []

    class_folder = os.path.join(dataset_path, predicted_class)
    files = os.listdir(class_folder)

    for i, dist in distances[:top_k]:
        img_path = os.path.join(class_folder, files[i % len(files)])
        results.append((img_path, dist))

    return results, predicted_class