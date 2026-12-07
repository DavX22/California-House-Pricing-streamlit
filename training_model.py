import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.ensemble import RandomForestRegressor
from transformers import Ratios
import pickle

df = pd.read_csv('housing.csv')
target = "median_house_value"
strat = pd.cut(df.median_income, [0, 1.5, 3, 4.5, 6, np.inf], labels=False)
train, test = train_test_split(df, test_size=0.2, random_state=0, stratify=strat)
X_train, y_train = train.drop(columns=target), train[target]

num_cols = ["longitude", "latitude", "housing_median_age", "median_income",
            "rooms_per_hh", "bedroom_ratio", "pop_per_hh"]

preprocessor = Pipeline([
    ("ratios", Ratios()),
    ("ct", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", RobustScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"]),
    ]))
])

model = Pipeline([
    ("pre", preprocessor),
    ("m", RandomForestRegressor(n_estimators=50, n_jobs=-1, random_state=0))
])

model.fit(X_train, y_train)

with open("model_housing_eda.pkl", "wb") as f:
    pickle.dump(model, f)