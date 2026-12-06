"""Use several input features to predict a number."""
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# Make a small practice dataset with five input features.
X, y = make_regression(n_samples=200, n_features=5, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Multiple linear regression combines all five features in its prediction.
model = LinearRegression()
model.fit(X_train, y_train)

score = r2_score(y_test, model.predict(X_test))
print(f"Multiple Linear R2 = {score:.3f}")