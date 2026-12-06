"""Fit a straight line using one input feature."""
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# Make a small practice dataset with five input features.
X, y = make_regression(n_samples=200, n_features=5, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Simple linear regression uses just one feature to predict the result.
model = LinearRegression()
model.fit(X_train[:, [0]], y_train)

score = r2_score(y_test, model.predict(X_test[:, [0]]))
print(f"Simple Linear R2 = {score:.3f}")