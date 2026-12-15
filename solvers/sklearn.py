import warnings

from benchopt import BaseSolver
from benchopt.stopping_criterion import SufficientProgressCriterion

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier


class Solver(BaseSolver):
    name = 'sklearn'

    install_cmd = 'conda'
    # newton-cholesky needs scikit-learn 1.2.
    requirements = ['scikit-learn>=1.2']

    parameters = {
        'solver': [
            'liblinear',
            'newton-cg',
            'newton-cholesky',
            'lbfgs',
            'sag',
            'saga',
            'sgd',
        ],
    }
    parameter_template = "{solver}"
    # A patience of 10 points lets the stochastic solvers pass their first
    # iterations, where the loss can be above its initial value.
    stopping_criterion = SufficientProgressCriterion(
        eps=1e-12, patience=10, strategy='iteration'
    )

    def skip(self):
        large = getattr(self.dataset_, "large", False)
        if self.solver == "newton-cholesky" and large:
            return "newton-cholesky forms a dense n_features^2 hessian"
        return None

    def set_objective(self, X, y, lmbd, fit_intercept):
        self.X, self.y, self.lmbd = X, y, lmbd

        warnings.filterwarnings('ignore', category=ConvergenceWarning)
        warnings.filterwarnings('ignore', category=UserWarning,
                                message='Line Search failed')

        if self.solver == 'sgd':
            self.clf = SGDClassifier(
                loss="log_loss", alpha=self.lmbd / (X.shape[0] * 2.0),
                penalty='l2', fit_intercept=fit_intercept, tol=1e-15,
                random_state=42, eta0=.01, learning_rate="constant"
            )
        else:
            # liblinear penalizes the intercept: scaling its constant column
            # by 100 makes that penalty negligible. Other solvers ignore it.
            self.clf = LogisticRegression(
                solver=self.solver, C=1 / self.lmbd,
                fit_intercept=fit_intercept, tol=1e-15,
                intercept_scaling=100
            )

    def run(self, n_iter):
        if self.solver == "sgd":
            n_iter += 1
        self.clf.max_iter = n_iter
        self.clf.fit(self.X, self.y)

    def get_result(self):
        coef = self.clf.coef_.flatten()
        if self.clf.fit_intercept:
            coef = np.r_[coef, self.clf.intercept_]
        return dict(beta=coef)
