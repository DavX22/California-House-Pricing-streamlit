from sklearn.base import BaseEstimator, TransformerMixin

class Ratios(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X = X.copy()
        X["rooms_per_hh"] = X.total_rooms / X.households
        X["bedroom_ratio"] = X.total_bedrooms / X.total_rooms
        X["pop_per_hh"] = X.population / X.households
        return X.drop(columns=["total_rooms", "total_bedrooms", "population", "households"])