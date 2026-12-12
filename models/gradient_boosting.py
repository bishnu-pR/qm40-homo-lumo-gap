import numpy as np
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class GradientBoostingRegressor:
    """
    XGBoost gradient boosting regressor.

    Args:
        n_estimators : number of boosting rounds
        max_depth    : maximum tree depth
        learning_rate: step size shrinkage
        subsample    : fraction of samples used per tree
        n_jobs       : parallel threads (-1 = all cores)
    """

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        n_jobs: int = -1,
    ):
        self.model = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale",  StandardScaler()),
            ("xgb",    XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                n_jobs=n_jobs,
                tree_method="hist",
                verbosity=0,
            )),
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
