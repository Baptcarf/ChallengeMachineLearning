import datetime
import time

from optuna import create_study
from optuna.samplers import TPESampler

from .config import N_JOBS, N_TRIALS, RANDOM_STATE, TIME_BUDGET
from .data import lireDataset
from .optimisation import Optimiseur


class AutoML:
    def __init__(self):
        self.dataset = None
        self.preprocessor = None
        self.model = None
        self.tache = None
        self.metrics = None
        self.optimiseur = None

    def fit(self, dataDest) -> None:
        data = lireDataset(dataDest)
        data.split()

        optimiseur = Optimiseur(task=data.tache)
        study = create_study(
            study_name=f"{data.path.name}_{datetime.datetime.now()}",
            sampler=TPESampler(seed=RANDOM_STATE),
            direction="maximize",
            storage="sqlite:///study.db",
        )
        study.optimize(
            lambda trial: optimiseur.optimisation(trial, data.train.x, data.train.y, data.valid.x, data.valid.y),
            n_trials=N_TRIALS,
            timeout=TIME_BUDGET,
            gc_after_trial=True,
            n_jobs=N_JOBS,
            show_progress_bar=True,
        )

        best = study.best_trial
        self.dataset = data
        self.tache = data.tache
        self.optimiseur = optimiseur
        self.model = optimiseur.fit_best(best, data.train.x, data.train.y)

        print("Meilleur modèle :", best.params["model"])
        print("Meilleur score :", study.best_value)
        print("Meilleurs paramètres :", best.user_attrs["params"])

    def eval(self) -> float:
        score = self.optimiseur.score(self.model, self.dataset.test.x, self.dataset.test.y)
        print(f"Score test ({self.optimiseur.scoring}) : {score:.4f}")
        return score

    def predict(self, test_path):
        self.test_path = test_path
