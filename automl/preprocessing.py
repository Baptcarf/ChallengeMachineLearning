"""
Prétraitement automatique des données pour le projet AutoML.

- Gestion des valeurs manquantes
- Valeurs infinies (+inf et -inf)
- Colonnes entièrement vides (100 % NaN)
- Nombre de colonnes incohérent entre train et test
- Traitement des variables numériques et catégorielles
- Gestion des matrices sparse
- Catégories inconnues lors de la prédiction
- Compatibilité avec fit() et predict()
- Données sans labels lors de predict()
"""

import logging
import warnings

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

TYPES = ("Numerical", "Categorical", "Binary")

# warnings de sklearn qu'on déclenche exprès (colonne vide supprimée, catégorie jamais vue)
WARNINGS_IGNORES = (".*Skipping features without any observed values.*", ".*unknown categories.*")


class Pretraitement(BaseEstimator, TransformerMixin):
    """
    A mettre dans un Pipeline avec le modèle : make_pipeline(Pretraitement(data.types), modele)

    Numerical : médiane + standardisation
    Binary : valeur la plus fréquente
    Categorical : one-hot, NaN = catégorie à part ("categorie") ou la plus fréquente ("frequente")
    Sparse : on ne densifie pas, MaxAbsScaler à la place du StandardScaler
    """

    def __init__(self, types: list[str], maxModalites: int = 50, imputationCat: str = "categorie"):
        self.types = types
        self.maxModalites = maxModalites
        self.imputationCat = imputationCat

    def _verifier(self, X):
        if not isinstance(X, np.ndarray) and not sparse.issparse(X):
            raise TypeError(f"Format non géré : {type(X).__name__}")
        if X.ndim != 2:
            raise ValueError(f"X doit être en 2D, reçu ndim={X.ndim}")
        if X.shape[1] != len(self.types):
            raise ValueError(f"{X.shape[1]} colonnes dans X mais {len(self.types)} types dans .type")

        X = X.astype(float, copy=True)  # copie pour pas toucher aux données de base
        if sparse.issparse(X):
            X = sparse.csr_matrix(X)
            X.data[np.isinf(X.data)] = np.nan  # on regarde que les valeurs stockées
        else:
            X[np.isinf(X)] = np.nan  # inf => NaN, comme ça l'imputer s'en occupe
        return X

    def _colonnes(self, typeColonne: str) -> list[int]:
        return [i for i, t in enumerate(self.types) if t == typeColonne]

    def _encodeurCat(self):
        if self.imputationCat not in ("categorie", "frequente"):
            raise ValueError(f"imputationCat inconnu : {self.imputationCat}")

        # Les catégories rares sont regroupées au dela de maxModalites
        # une catégorie jamais vue au train va dans ce groupe (ou que des 0 s'il n'existe pas)
        oneHot = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=self.maxModalites, sparse_output=False)
        if self.imputationCat == "categorie":
            return make_pipeline(oneHot)  # le OneHotEncoder fait déjà une colonne pour les NaN
        return make_pipeline(SimpleImputer(strategy="most_frequent"), oneHot)

    @staticmethod
    def _nanEnZero(X):
        X = X.copy()
        X.data[np.isnan(X.data)] = 0.0
        X.eliminate_zeros()
        return X

    def fit(self, X, y=None):
        inconnus = set(self.types) - set(TYPES)
        if inconnus:
            raise ValueError(f"Types inconnus dans .type : {sorted(inconnus)}")

        X = self._verifier(X)
        self.isSparse_ = sparse.issparse(X)
        self.colNum_ = self._colonnes("Numerical")
        self.colCat_ = self._colonnes("Categorical")
        self.colBin_ = self._colonnes("Binary")

        with warnings.catch_warnings():
            for w in WARNINGS_IGNORES:
                warnings.filterwarnings("ignore", message=w)

            if self.isSparse_:
                # Que les colonnes cat et bin sont densifiées (en général y en a peu)
                # Limite : un sparse avec beaucoup de colonnes cat/bin prendrait beaucoup de mémoire ici
                self.encNum_ = MaxAbsScaler().fit(self._nanEnZero(X[:, self.colNum_])) if self.colNum_ else None
                self.encCat_ = self._encodeurCat().fit(X[:, self.colCat_].toarray()) if self.colCat_ else None
                self.encBin_ = SimpleImputer(strategy="most_frequent").fit(X[:, self.colBin_].toarray()) if self.colBin_ else None
            else:
                transformers = []
                if self.colNum_:
                    transformers.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), self.colNum_))
                if self.colBin_:
                    transformers.append(("bin", SimpleImputer(strategy="most_frequent"), self.colBin_))
                if self.colCat_:
                    transformers.append(("cat", self._encodeurCat(), self.colCat_))
                # Les colonnes 100 % NaN sont supprimées par le SimpleImputer
                self.ct_ = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0).fit(X)

        self.nFeaturesSortie_ = self.transform(X[:1]).shape[1]
        logger.info(
            f"Prétraitement {'sparse' if self.isSparse_ else 'dense'} : {len(self.colNum_)} num, {len(self.colCat_)} cat, "
            f"{len(self.colBin_)} bin, {X.shape[1]} -> {self.nFeaturesSortie_} colonnes"
        )
        return self

    def transform(self, X):
        check_is_fitted(self, "isSparse_")
        X = self._verifier(X)
        if sparse.issparse(X) != self.isSparse_:
            raise ValueError("Pas le même format (dense/sparse) qu'au fit")

        with warnings.catch_warnings():
            for w in WARNINGS_IGNORES:
                warnings.filterwarnings("ignore", message=w)

            if not self.isSparse_:
                return self.ct_.transform(X)

            blocs = []
            if self.encNum_ is not None:
                blocs.append(self.encNum_.transform(self._nanEnZero(X[:, self.colNum_])))
            if self.encBin_ is not None:
                blocs.append(sparse.csr_matrix(self.encBin_.transform(X[:, self.colBin_].toarray())))
            if self.encCat_ is not None:
                blocs.append(sparse.csr_matrix(self.encCat_.transform(X[:, self.colCat_].toarray())))
            return sparse.hstack(blocs, format="csr")
