# -*- coding: utf-8 -*-
"""Model pipelines. All preprocessing is inside a scikit-learn Pipeline, so it is
fitted on the training data only when pipeline.fit(X_train, y_train) is called."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODELS = ["logreg", "rf"]
MODEL_NAMES = {"logreg": "Logistic Regression", "rf": "Random Forest"}


def build_model(model, numeric, categorical, seed):
    transformers = []
    if numeric:
        # Logistic Regression needs scaled inputs; trees do not.
        transformers.append(("num", StandardScaler() if model == "logreg" else "passthrough", numeric))
    if categorical:
        # A14 / A65 etc. stay as their own categories; unseen categories in test are ignored.
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    if model == "logreg":
        clf = LogisticRegression(max_iter=5000, random_state=seed)
    elif model == "rf":
        clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    else:
        raise ValueError(model)
    return Pipeline([("pre", pre), ("clf", clf)])
