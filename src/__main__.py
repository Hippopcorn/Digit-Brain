from sklearn.datasets import fetch_openml
import numpy as np


def main():
    print("Chargement de MNIST...")
    # fetch_openml télécharge le dataset depuis OpenML
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)

    # X contient les images (784 pixels), y contient les labels (0 à 9)
    X, y = mnist["data"], mnist["target"].astype(int)

    print(f"Format des données : {X.shape}")


if __name__ == "__main__":
    main()
