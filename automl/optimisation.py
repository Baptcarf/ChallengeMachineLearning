from typing import Any

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer

from .config import RANDOM_STATE


class _PrefixedTrial:
    """Ajoute automatiquement un préfixe aux noms des suggest_*"""

    def __init__(self, trial, prefix: str) -> None:
        self._trial = trial
        self._prefix = prefix

    def __getattr__(self, attr: str) -> Any:
        # Récupère l'attribut ou la méthode d'origine
        method = getattr(self._trial, attr)

        # Si ce n'est pas une méthode de suggestion, on la renvoie directement
        if not attr.startswith("suggest_"):
            return method

        def suggest_with_prefix(name: str, *args, **kwargs):
            prefixed_name = f"{self._prefix}_{name}"
            return method(prefixed_name, *args, **kwargs)

        return suggest_with_prefix


class RidgeModel:
    name = "ridge"

    def suggest(self, trial):
        return {"alpha": trial.suggest_float("alpha", 1e-4, 1e4, log=True)}

    def build(self, task, params):
        return Ridge(**params)


class LogisticRegressionModel:
    name = "logistic_regression"

    def suggest(self, trial):
        params = {
            "C": trial.suggest_float("C", 1e-3, 10, log=True),
            "solver": trial.suggest_categorical("solver", ["lbfgs", "saga"]),
            "max_iter": trial.suggest_int("max_iter", 100, 500, step=100),
        }
        if params["solver"] == "saga":
            params["l1_ratio"] = trial.suggest_float("l1_ratio", 0, 1)
        return params

    def build(self, task, params):
        return LogisticRegression(**params, random_state=RANDOM_STATE)


class RandomForestModel:
    name = "random_forest"

    def suggest(self, trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 2, 32),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }

    def build(self, task, params):
        cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
        return cls(**params, random_state=RANDOM_STATE)


MODELES_PAR_TACHE = {
    "regression": [RidgeModel(), RandomForestModel()],
    "binary": [LogisticRegressionModel(), RandomForestModel()],
    "multiclass": [LogisticRegressionModel(), RandomForestModel()],
    "multilabel": [RandomForestModel()],
}


class Optimiseur:
    def __init__(self, task, n_jobs=1):
        self.task = task
        self.n_jobs = n_jobs
        self.modeles = {m.name: m for m in MODELES_PAR_TACHE[task]}
        self.scoring = "r2" if task == "regression" else "f1_weighted"
        self.scorer = get_scorer(self.scoring)

    def _prepare_y(self, y):
        if self.task == "regression" or self.task == "binary":
            return y.ravel()

        if self.task == "multiclass":
            return y.argmax(axis=1) if y.ndim == 2 else y.ravel()

        return y  # multilabel: chaque colonne reste une étiquette

    def optimisation(self, trial, X_train, y_train, X_valid, y_valid):
        modele = self.modeles[trial.suggest_categorical("model", list(self.modeles))]
        params = modele.suggest(_PrefixedTrial(trial, modele.name))
        trial.set_user_attr("params", params)

        estimator = modele.build(self.task, params)
        estimator.fit(X_train, self._prepare_y(y_train))
        return self.score(estimator, X_valid, y_valid)

    def score(self, estimator, X, y):
        return self.scorer(estimator, X, self._prepare_y(y))

    def fit_best(self, trial, X, y):
        modele = self.modeles[trial.params["model"]]
        estimator = modele.build(self.task, trial.user_attrs["params"])
        return estimator.fit(X, self._prepare_y(y))
