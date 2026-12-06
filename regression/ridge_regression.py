"""Use Ridge regularization to keep model weights from growing too large."""
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# Make a small practice dataset with five input features.
X, y = make_regression(n_samples=200, n_features=5, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Ridge adds an L2 penalty: it shrinks weights but usually keeps them nonzero.
model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

score = r2_score(y_test, model.predict(X_test))
print(f"Ridge Regression R2 = {score:.3f}")