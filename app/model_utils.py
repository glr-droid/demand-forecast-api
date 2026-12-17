### Loading the saved model from Assignment #1 and defining the features it expects

import numpy as np
import joblib
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from sklearn.utils.validation import check_array, check_is_fitted

MODEL_PATH = "models/demand_model.pkl"

## Features the model expects, in the same order as in Assignment #1 (same order used to train the model)
FEATURES = [
    "units_last_1m", "units_last_3m", "units_last_6m", "units_same_q_last_year",
    "n_orders_3m", "n_customers_3m", "avg_qty_per_line_3m", "price",
    "product_age_days", "days_since_last_sale", "return_rate",
]


## Maximum values seen in the Assignment #1 training data (used to warn about unusual inputs)
TRAINING_MAX = {
    "units_last_1m": 6544, "units_last_3m": 12102, "units_last_6m": 26021,
    "units_same_q_last_year": 30603, "n_orders_3m": 548, "n_customers_3m": 332,
    "avg_qty_per_line_3m": 538.67, "price": 165, "product_age_days": 638,
    "days_since_last_sale": 183,
}


## Same custom transformer and function as in Assignment #1 (needed to load the model)
## capping each feature at the 1st and 99th percentiles
class Winsorizer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = check_array(X)
        self.lower_ = np.quantile(X, self.lower, axis=0)
        self.upper_ = np.quantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_array(X)
        assert self.n_features_in_ == X.shape[1]
        return np.clip(X, self.lower_, self.upper_)

## Reversing the log transformation of the target, with negative predictions set to 0
def expm1_clip(z):
    return np.clip(np.expm1(z), 0, None)


## Loading the saved model (the custom objects are registered in __main__ because the model was saved from a notebook)
def load_model(path=MODEL_PATH):
    import __main__
    __main__.Winsorizer = Winsorizer
    __main__.expm1_clip = expm1_clip
    return joblib.load(path)
