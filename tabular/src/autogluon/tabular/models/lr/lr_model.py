from __future__ import annotations

import logging
import re
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse
import sklearn
from packaging.version import parse as parse_version
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from autogluon.common.features.types import R_BOOL, R_CATEGORY, R_FLOAT, R_INT, R_OBJECT, S_BOOL, S_TEXT_AS_CATEGORY
from autogluon.common.utils.log_utils import fix_sklearnex_logging_if_kaggle
from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.core.constants import BINARY, REGRESSION
from autogluon.core.models import AbstractModel
from autogluon.core.utils.exceptions import TimeLimitExceeded

from .hyperparameters.parameters import (
    IGNORE,
    INCLUDE,
    ONLY,
    _get_solver,
    get_param_baseline,
    get_penalty,
    preprocess_params_set,
)
from .hyperparameters.searchspaces import get_default_searchspace
from .lr_preprocessing_utils import NlpDataPreprocessor, OheFeaturesGenerator

logger = logging.getLogger(__name__)


# TODO: Can Bagged LinearModels be combined during inference to 1 model by averaging their weights?
#  What about just always using refit_full model? Should we even bag at all? Do we care that its slightly overfit?
class LinearModel(AbstractModel):
    """
    Linear model (scikit-learn): https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

    Model backend differs depending on problem_type:

        'binary' & 'multiclass': https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

        'regression': https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html#sklearn.linear_model.Ridge
    """

    ag_key = "LR"
    ag_name = "LinearModel"
    ag_priority = 30
    seed_name = "random_state"
    _default_ag_args_ensemble_extra = {"vary_seed_across_folds": True}  # trained: a seed per fold model
    _supported_problem_types = ["binary", "multiclass", "regression"]

    _default_auxiliary_params_extra = dict(
        valid_raw_types=[R_BOOL, R_INT, R_FLOAT, R_CATEGORY],
        ignored_type_group_special=[S_TEXT_AS_CATEGORY],
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._pipeline = None

    # noinspection PyUnresolvedReferences
    def _get_model_type(self):
        penalty = get_penalty(self.params)
        # FIXME: False by default because AdultIncome dataset shows worse results with use_daal=True.
        #  Version: scikit-learn-intelex-2024.4.0
        #                     model  score_test  score_val eval_metric
        #  0            LinearModel    0.902293   0.904318     roc_auc
        #  1  LinearModel_SKLEARNEX    0.863535   0.873544     roc_auc
        if self.params_aux.get("use_daal", False):
            # Appears to give 20x training speedup when enabled
            try:
                from sklearnex.linear_model import Lasso, LogisticRegression, Ridge

                fix_sklearnex_logging_if_kaggle()  # Fix logging verbosity if in Kaggle notebook environment

                logger.log(15, "\tUsing sklearnex LR backend...")
            except Exception:
                from sklearn.linear_model import Lasso, LogisticRegression, Ridge
        else:
            from sklearn.linear_model import Lasso, LogisticRegression, Ridge
        if self.problem_type == REGRESSION:
            model_type = Lasso if penalty == "L1" else Ridge
        else:
            model_type = LogisticRegression
        return model_type

    def _tokenize(self, s):
        return re.split("[ ]+", s)

    def _get_types_of_features(self, df):
        """Returns dict with keys: : 'continuous', 'skewed', 'onehot', 'embed', 'language', values = ordered list of feature-names falling into each category.
        Each value is a list of feature-names corresponding to columns in original dataframe.
        """
        continuous_featnames = self._feature_metadata.get_features(
            valid_raw_types=[R_INT, R_FLOAT], invalid_special_types=[S_BOOL]
        )
        categorical_featnames = self._feature_metadata.get_features(valid_raw_types=[R_CATEGORY, R_OBJECT])
        bool_featnames = self._feature_metadata.get_features(required_special_types=[S_BOOL])
        language_featnames = []  # TODO: Disabled currently, have to pass raw text data features here to function properly
        return self._select_features(
            df=df,
            categorical_featnames=categorical_featnames,
            language_featnames=language_featnames,
            continuous_featnames=continuous_featnames,
            bool_featnames=bool_featnames,
        )

    def _select_features(self, df, **kwargs):
        features_selector = {
            INCLUDE: self._select_features_handle_text_include,
            ONLY: self._select_features_handle_text_only,
            IGNORE: self._select_features_handle_text_ignore,
        }.get(self.params.get("handle_text", IGNORE), self._select_features_handle_text_ignore)
        return features_selector(df=df, **kwargs)

    # TODO: handle collinear features - they will impact results quality
    def _preprocess(self, X, is_train=False, **kwargs):
        if is_train:
            feature_types = self._get_types_of_features(X)
            X = self._preprocess_train(X, feature_types, self.params["vectorizer_dict_size"])
        else:
            X = self._pipeline.transform(X)
        return X

    def _preprocess_train(self, X, feature_types, vect_max_features):
        transformer_list = []
        if feature_types.get("language", None):
            pipeline = Pipeline(
                steps=[
                    ("preparator", NlpDataPreprocessor(nlp_cols=feature_types["language"])),
                    (
                        "vectorizer",
                        TfidfVectorizer(
                            ngram_range=self.params["proc.ngram_range"],
                            sublinear_tf=True,
                            max_features=vect_max_features,
                            tokenizer=self._tokenize,
                        ),
                    ),
                ]
            )
            transformer_list.append(("vect", pipeline, feature_types["language"]))
        if feature_types.get("onehot", None):
            pipeline = Pipeline(
                steps=[
                    ("generator", OheFeaturesGenerator()),
                ]
            )
            transformer_list.append(("cats", pipeline, feature_types["onehot"]))
        if feature_types.get("continuous", None):
            pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy=self.params["proc.impute_strategy"])),
                    ("scaler", StandardScaler()),
                ]
            )
            transformer_list.append(("cont", pipeline, feature_types["continuous"]))
        if feature_types.get("bool", None):
            pipeline = Pipeline(steps=[("scaler", StandardScaler())])
            transformer_list.append(("bool", pipeline, feature_types["bool"]))
        if feature_types.get("skewed", None):
            pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy=self.params["proc.impute_strategy"])),
                    (
                        "quantile",
                        QuantileTransformer(output_distribution="normal", random_state=self.random_seed),
                    ),  # Or output_distribution = 'uniform'
                ]
            )
            transformer_list.append(("skew", pipeline, feature_types["skewed"]))
        self._pipeline = ColumnTransformer(transformers=transformer_list)
        return self._pipeline.fit_transform(X)

    def _set_default_params(self):
        default_params = {"fit_intercept": True}
        if self.problem_type != REGRESSION:
            default_params.update(
                {"solver": _get_solver(self.problem_type, penalty=self._user_params.get("penalty", "L2"))}
            )
        default_params.update(get_param_baseline())
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _get_default_searchspace(self):
        return get_default_searchspace(self.problem_type)

    def _fit(self, X, y, time_limit=None, num_cpus=-1, sample_weight=None, **kwargs):
        time_fit_start = time.time()
        X = self.preprocess(X, y=y, is_train=True)
        if self.problem_type == BINARY:
            y = y.astype(int).values

        params = {k: v for k, v in self.params.items() if k not in preprocess_params_set}
        if self.problem_type != REGRESSION:
            penalty = get_penalty(self.params)
            if parse_version(sklearn.__version__).release >= (1, 8):
                # sklearn 1.8 replaced penalty with l1_ratio for logistic regression.
                params["l1_ratio"] = 1.0 if penalty == "L1" else 0.0
            else:
                params["penalty"] = penalty.lower()
        if "n_jobs" not in params:
            if self.problem_type != REGRESSION:
                params["n_jobs"] = num_cpus

        # Ridge/Lasso are using alpha instead of C, which is C^-1
        # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html#sklearn.linear_model.Ridge
        if self.problem_type == REGRESSION:
            if "alpha" not in params:
                # For numerical reasons, using alpha = 0 with the Lasso object is not advised, so we add epsilon
                params["alpha"] = 1 / (params["C"] if params["C"] != 0 else 1e-8)
            params.pop("C", None)

        logger.log(15, "Training Model with the following hyperparameter settings:")
        logger.log(15, params)

        max_iter = params.pop("max_iter", 10000)

        # TODO: copy_X=True currently set during regression problem type, could potentially set to False to avoid unnecessary data copy.
        model_cls = self._get_model_type()

        time_fit_model_start = time.time()
        if time_limit is not None:
            time_left = time_limit - (time_fit_model_start - time_fit_start)
            time_left = time_left - 0.2  # Account for 0.2s of overhead
            if time_left <= 0:
                raise TimeLimitExceeded
        else:
            time_left = None

        fit_args = dict(X=X, y=y)
        if sample_weight is not None:
            fit_args["sample_weight"] = sample_weight

        if time_left is not None and self._continues_from_coefficients(model_cls, params):
            model, total_iter = self._fit_in_stages(model_cls, params, fit_args, max_iter, time_left)
        else:
            if time_left is not None and self._solves_by_iterating_on_sparse(model_cls, params, X):
                max_iter = self._max_iter_for_time(X, max_iter, time_left)
            model = self._fit_stage(model_cls(max_iter=max_iter, **params), fit_args)
            total_iter = max_iter

        self.model = model
        self.params_trained["max_iter"] = total_iter

    @staticmethod
    def _fit_stage(model, fit_args: dict):
        with warnings.catch_warnings():
            # Filter the not-converged warning since we are purposefully training in increments.
            # FIXME: Annoyingly, this doesn't filter the warning on Mac due to how multiprocessing works when n_cpus>1. Unsure how to fix.
            warnings.simplefilter(action="ignore", category=UserWarning)
            return model.fit(**fit_args)

    @staticmethod
    def _continues_from_coefficients(model_cls, params: dict) -> bool:
        """Whether a second call to `fit` continues from the coefficients of the first (`warm_start`)."""
        if model_cls.__name__ == "LogisticRegression":
            return params.get("solver") != "liblinear"
        return model_cls.__name__ == "Lasso"

    def _fit_in_stages(self, model_cls, params: dict, fit_args: dict, max_iter: int, time_left: float):
        """Fit a model that continues from its coefficients, in stages that fit into `time_left` seconds.

        The solver cannot be stopped from outside, so a stage is what has to fit into the time left.
        A first stage of one iteration measures what an iteration costs, with the overhead of a call to `fit`.
        If 100 iterations fit into the time left at that cost, the fit starts over with a first stage of 100
        iterations, which is the whole fit of a model that converges within them. Otherwise it continues from
        the one iteration. Every later stage has as many iterations as all stages before it together, capped
        to 80% of the time left at the cost measured so far. The fit ends when the solver converges, when
        `max_iter` is reached, or when no iteration fits into the time left.

        Returns the model and the number of iterations its stages allowed.

        Raises
        ------
        TimeLimitExceeded
            If the first iteration alone takes longer than `time_left`.
        """
        time_start = time.time()
        params = {**params, "warm_start": True}

        def converged(model, num_iter: int) -> bool:
            try:
                return int(np.max(model.n_iter_)) < num_iter
            except (AttributeError, TypeError, ValueError):
                return False

        model = self._fit_stage(model_cls(max_iter=1, **params), fit_args)
        done = 1
        spent = time.time() - time_start
        if spent >= time_left:
            logger.warning(f"\tOne solver iteration took {spent:.1f}s and the time left was {time_left:.1f}s.")
            raise TimeLimitExceeded
        first_stage = min(100, max_iter)
        if first_stage > 1 and spent * first_stage <= time_left - spent:
            model = self._fit_stage(model_cls(max_iter=first_stage, **params), fit_args)
            done = first_stage
            if converged(model, first_stage):
                return model, done
        while done < max_iter:
            spent = max(time.time() - time_start, 1e-9)
            stage = min(done, max_iter - done, int(0.8 * (time_left - spent) * done / spent))
            if stage < 1:
                logger.warning(f"\tEarly stopping due to lack of time remaining. Fit {done}/{max_iter} iters...")
                break
            model.max_iter = stage
            model = self._fit_stage(model, fit_args)
            done += stage
            if converged(model, stage):
                break
        return model, done

    @staticmethod
    def _solves_by_iterating_on_sparse(model_cls, params: dict, X) -> bool:
        """Whether Ridge solves this fit with a solver that does one product with `X` and one with `X.T` per iteration.

        Ridge solves sparse data by conjugate gradient unless a solver is named. It cannot continue from its
        coefficients, so `max_iter` is its only handle on the fit time. Dense data is solved directly, in a
        time that no parameter changes.
        """
        return (
            model_cls.__name__ == "Ridge"
            and scipy.sparse.issparse(X)
            and params.get("solver", "auto") in ("auto", "sparse_cg", "lsqr")
            and not params.get("positive", False)
        )

    @staticmethod
    def _seconds_per_product_pair(X) -> float:
        """Seconds for one product with sparse `X` and one with its transpose, the fastest of three."""
        vector = np.ones(X.shape[1])
        X_transposed = X.T
        seconds = []
        for _ in range(3):
            start = time.perf_counter()
            X_transposed @ (X @ vector)
            seconds.append(time.perf_counter() - start)
        return min(seconds)

    def _max_iter_for_time(self, X, max_iter: int, time_left: float) -> int:
        """`max_iter` lowered to the iterations of an iterative Ridge solver that fit into half of `time_left`.

        Half, because an iteration also updates its vectors and the solver sets up before the first one.

        Raises
        ------
        TimeLimitExceeded
            If not even one iteration fits.
        """
        seconds_per_iter = max(self._seconds_per_product_pair(X), 1e-9)
        max_iter_time = int(0.5 * time_left / seconds_per_iter)
        if max_iter_time < 1:
            raise TimeLimitExceeded
        if max_iter_time < max_iter:
            logger.warning(
                f"\tLimiting the solver to {max_iter_time}/{max_iter} iters to fit into the time remaining "
                f"({seconds_per_iter:.3f}s per iter)..."
            )
        return min(max_iter, max_iter_time)

    def _select_features_handle_text_include(
        self, df, categorical_featnames, language_featnames, continuous_featnames, bool_featnames
    ):
        types_of_features = dict()
        types_of_features.update(self._select_continuous(df, continuous_featnames))
        types_of_features.update(self._select_bool(df, bool_featnames))
        types_of_features.update(self._select_categorical(df, categorical_featnames))
        types_of_features.update(self._select_text(df, language_featnames))
        return types_of_features

    def _select_features_handle_text_only(
        self, df, categorical_featnames, language_featnames, continuous_featnames, bool_featnames
    ):
        types_of_features = dict()
        types_of_features.update(self._select_text(df, language_featnames))
        return types_of_features

    def _select_features_handle_text_ignore(
        self, df, categorical_featnames, language_featnames, continuous_featnames, bool_featnames
    ):
        types_of_features = dict()
        types_of_features.update(self._select_continuous(df, continuous_featnames))
        types_of_features.update(self._select_bool(df, bool_featnames))
        types_of_features.update(self._select_categorical(df, categorical_featnames))
        return types_of_features

    def _select_categorical(self, df, features):
        return dict(onehot=features)

    def _select_continuous(self, df, features):
        # continuous = numeric features to rescale
        # skewed = features to which we will apply power (ie. log / box-cox) transform before normalization
        types_of_features = defaultdict(list)
        skew_threshold = self.params["proc.skew_threshold"]
        for feature in features:
            if skew_threshold is not None and (np.abs(df[feature].skew()) > self.params["proc.skew_threshold"]):
                types_of_features["skewed"].append(feature)
            else:
                types_of_features["continuous"].append(feature)
        return types_of_features

    def _select_text(self, df, features):
        return dict(language=features)

    def _select_bool(self, df, features):
        return dict(bool=features)

    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X: pd.DataFrame,
        **kwargs,
    ) -> int:
        mem_est = 15 * get_approximate_df_mem_usage(X).sum()
        cat_cols = X.select_dtypes(include=["category", "object"]).columns
        n_ohe_features = sum(X[col].nunique() for col in cat_cols)
        mem_est += min(len(X), 100_000) * n_ohe_features
        return mem_est

    def _get_maximum_resources(self) -> dict[str, int | float]:
        # no GPU support
        return {"num_gpus": 0}

    def _more_tags(self):
        # `can_refit_full=True` because validation data isn't used during fit.
        return {"can_refit_full": True}
