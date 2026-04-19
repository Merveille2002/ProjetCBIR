import os
import cv2
import numpy as np
from features import extract_features

dataset_path = "dataset"

X = []
y = []

for label in os.listdir(dataset_path):
    folder = os.path.join(dataset_path, label)

    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        image = cv2.imread(path)

        if image is None:
            continue

        features = extract_features(image, "all")

        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

os.makedirs("features", exist_ok=True)

np.save("features/X.npy", X)
np.save("features/y.npy", y)

print(" Features sauvegardées")