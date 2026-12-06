"""Train a linear regression model with small iterative updates."""
from sklearn.datasets import make_regression
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Make a small practice dataset with five input features.
X, y = make_regression(n_samples=200, n_features=5, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SGD learns in small steps; scaling helps keep those steps well behaved.
model = make_pipeline(
    StandardScaler(), SGDRegressor(max_iter=1000, random_state=42)
)
model.fit(X_train, y_train)

score = r2_score(y_test, model.predict(X_test))
print(f"SGD Regression R2 = {score:.3f}")