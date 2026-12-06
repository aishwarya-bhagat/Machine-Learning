"""Classify Iris flowers by combining predictions from many decision trees."""
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Each tree sees a varied sample; their votes combine into the final answer.
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print(f"Random Forest accuracy = {model.score(X_test, y_test):.3f}")