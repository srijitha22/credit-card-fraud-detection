# custom_transformers.py
from sklearn.base import BaseEstimator, TransformerMixin

class AmountTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        return X.values.reshape(-1, 1)