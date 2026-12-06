"""Classify Iris flowers with a support vector machine."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SVM finds a separating boundary; the RBF kernel can make curved boundaries.
# Scaling helps the model compare all features fairly.
model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))
model.fit(X_train, y_train)
print(f"SVM accuracy = {model.score(X_test, y_test):.3f}")