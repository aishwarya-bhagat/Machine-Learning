"""Classify Iris flowers by looking at their closest neighbors."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# KNN takes a majority vote among the 5 nearest examples; scaling keeps
# features with larger numeric ranges from overpowering the others.
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
print(f"KNN accuracy = {model.score(X_test, y_test):.3f}")