"""Reduce the Iris data to two principal components with PCA."""
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# PCA does not need flower labels; it finds directions with the most variation.
X, _ = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)

# Keeping two components turns the four input features into two new features.
model = PCA(n_components=2)
X_2d = model.fit_transform(X)
print("New shape:", X_2d.shape)
print("Variance explained by each component:", model.explained_variance_ratio_.round(3))