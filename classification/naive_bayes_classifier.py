"""Classify Iris flowers with the Gaussian Naive Bayes model."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Naive Bayes uses probabilities and treats the input features as independent.
model = GaussianNB()
model.fit(X_train, y_train)
print(f"Naive Bayes accuracy = {model.score(X_test, y_test):.3f}")