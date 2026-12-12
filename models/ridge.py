import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


class RidgeRegressor:
    """
    Ridge regression wrapper with preprocessing.

    Args:
        alpha: regularisation strength (larger = more regularisation)
    """

    def __init__(self, alpha: float = 10.0):
        self.model = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale",  StandardScaler()),
            ("ridge",  Ridge(alpha=alpha)),
        ])

    def train(self, X_train, y_train) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.predict(X_test)
        return {
            "MAE":  mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R2":   r2_score(y_test, y_pred),
        }
