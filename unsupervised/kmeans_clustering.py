"""Group Iris flowers into clusters without using their known labels."""
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# Unsupervised learning looks for patterns without being given the answers.
X, _ = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)

# K-Means assigns points to nearby centers, then moves centers and repeats.
model = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = model.fit_predict(X)
print("Cluster sizes:", [int((labels == i).sum()) for i in range(3)])
print("Inertia (lower = tighter clusters):", round(model.inertia_, 2))