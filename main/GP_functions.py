import warnings
import torch
import os

import gpytorch
from gpytorch.utils.warnings import GPInputWarning
from linear_operator.utils.warnings import NumericalWarning
from gpytorch.models import ExactGP
from gpytorch.likelihoods import DirichletClassificationLikelihood
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, RBFKernel, MaternKernel

from model_utils import *

# Columns that must never reach the feature matrix. pct_binding / pct_inhibition
# are what `active` is thresholded from, so their presence is label leakage;
# fold / subset / active are bookkeeping. This set is the guard that catches a
# stale nonfeat_cols list before it silently trains on the wrong width.
FORBIDDEN_FEATURE_COLS = {
    "pct_binding", "pct_inhibition", "active", "fold", "subset",
    "NEK", "compound_id", "base_rdkit_smiles",
}

# Default number of Monte Carlo draws used to estimate class probabilities.
# Keep it identical across the k-fold, production and external runs so every
# reported probability carries the same amount of Monte Carlo noise.
DEFAULT_N_SAMPLES = 4096


def feature_columns(df, nonfeat_cols):
    """Return the feature column names, in DataFrame order, with guards.

    Raises if any FORBIDDEN_FEATURE_COLS survived the nonfeat_cols drop, or if
    any surviving column is non-numeric. This is what prevents a 2048 vs 2049
    width mismatch from being discovered only when an old pickle refuses to
    predict.
    """
    cols = [c for c in df.columns if c not in set(nonfeat_cols)]
    leaked = sorted(set(cols) & FORBIDDEN_FEATURE_COLS)
    if leaked:
        raise ValueError(
            f"these columns would be used as features but must not be: {leaked}. "
            f"Add them to nonfeat_cols (or drop them upstream)."
        )
    bad = [c for c in cols if not np.issubdtype(df[c].dtype, np.number)]
    if bad:
        raise ValueError(f"non-numeric feature columns: {bad[:10]}")
    return cols


# Model labels used for model_spec values, file names and --kernels flags, and
# the gpytorch kernel each one builds.
GP_KERNEL_BY_LABEL = {'GP_M': 'matern', 'GP_RBF': 'RBF'}


def parse_lengthscale_init(value):
    """CLI value -> gp_models(lengthscale_init=...): None, 'median', or a positive float."""
    if value is None or str(value).lower() in ('none', 'default'):
        return None
    if str(value).lower() == 'median':
        return 'median'
    out = float(value)
    if out <= 0:
        raise ValueError(f"lengthscale init must be positive, got {value!r}")
    return out


class DirichletGPModel(ExactGP):
    """
    A Dirichlet Gaussian Process (GP) model for multi-class classification.
    This model uses a Gaussian Process with a Dirichlet prior to handle multi-class classification tasks.
    It extends the ExactGP class from GPyTorch, a library for Gaussian Processes in PyTorch.
    Attributes:
        mean_module (gpytorch.means.ConstantMean): The mean module for the GP, initialized with a constant mean function for each class.
        covar_module (gpytorch.kernels.ScaleKernel): The covariance module for the GP, using a scaled RBF kernel for each class.

    Args:
        train_x (torch.Tensor): Training data features.
        train_y (torch.Tensor): Training data labels.
        likelihood (gpytorch.likelihoods.Likelihood): The likelihood function.
        num_classes (int): The number of classes for the classification task.
        kernal (str): 'GP_M' (Matern, nu=0.5) or 'GP_RBF'.
    """

    def __init__(self, train_x, train_y, likelihood, num_classes, kernal, lengthscale_init=None):
        super(DirichletGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean(batch_shape=torch.Size((num_classes,)))
        kernel_type = GP_KERNEL_BY_LABEL.get(kernal)
        if kernel_type == 'matern':
            self.covar_module = ScaleKernel(MaternKernel(nu=0.5, batch_shape=torch.Size((num_classes,))),
                batch_shape=torch.Size((num_classes,))
            )
        elif kernel_type == 'RBF':
            self.covar_module = ScaleKernel(
            RBFKernel(batch_shape=torch.Size((num_classes,))),
            batch_shape=torch.Size((num_classes,)),)

        else:
            raise ValueError(f"Invalid kernel: {kernal!r}. Supported kernels are {list(GP_KERNEL_BY_LABEL)}.")
        if lengthscale_init is not None:
            self.covar_module.base_kernel.lengthscale = float(lengthscale_init)

    def forward(self, x):
        """
        Forward pass through the GP model.
        Args:
            x (torch.Tensor): Input data features.
        Returns:
            gpytorch.distributions.MultivariateNormal: The multivariate normal distribution representing the GP posterior.
        """
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class Trainer:

    def __init__(self, model, likelihood, iterations):
        self.model = model
        self.likelihood = likelihood
        smoke_test = ('CI' in os.environ)
        self.n_iterations = 2 if smoke_test else iterations
        self.cholesky_jitter = 1e-5
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        self.loss_fn = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        # Populated by train(); lets the caller check convergence instead of
        # scraping stdout.
        self.loss_history = []
        self.lengthscale_history = []

    def train(self, train_x):
        self.model.train()
        self.likelihood.train()
        for i in range(self.n_iterations + 1):
            self.optimizer.zero_grad()
            with gpytorch.settings.cholesky_jitter(self.cholesky_jitter):
                output = self.model(train_x)
                loss = -self.loss_fn(output, self.likelihood.transformed_targets).sum()
            loss.backward()
            ls = self.model.covar_module.base_kernel.lengthscale.mean().item()
            self.loss_history.append(loss.item())
            self.lengthscale_history.append(ls)
            if (i % 100 == 0):
                print('Iter %d/%d - Loss: %.3f   lengthscale: %.3f   noise: %.3f' % (
                    i + 1, self.n_iterations, loss.item(), ls,
                    self.model.likelihood.second_noise_covar.noise.mean().item()
                ))
            self.optimizer.step()

    def fit_diagnostics(self):
        """Convergence summary, for checking that the kernel actually learned.

        A ScaleKernel over 2048-bit Morgan fingerprints starts at the GPyTorch
        default lengthscale (~0.69) while Euclidean distances between bit
        vectors are ~7-10, so the initial kernel is numerically diagonal. If
        `lengthscale_final` has barely moved from `lengthscale_init`, or
        `loss_rel_change_last_100` is still large, 300 Adam steps at lr 0.1 were
        not enough and poor recall is kernel misspecification rather than class
        imbalance.
        """
        if not self.loss_history:
            return {}
        losses = np.asarray(self.loss_history)
        tail = losses[-100:] if len(losses) > 100 else losses
        denom = abs(tail[0]) if abs(tail[0]) > 0 else 1.0
        return {
            "loss_init": float(losses[0]),
            "loss_final": float(losses[-1]),
            "loss_rel_change_last_100": float(abs(tail[-1] - tail[0]) / denom),
            "lengthscale_init": float(self.lengthscale_history[0]),
            "lengthscale_final": float(self.lengthscale_history[-1]),
            "noise_final": float(self.model.likelihood.second_noise_covar.noise.mean().item()),
            "n_iterations_run": len(losses),
        }

    def predict(self, input, n_samples=DEFAULT_N_SAMPLES, threshold=0.5, mc_seed=None):
        """
        Make predictions using the GP model.

        Class probabilities are estimated by Monte Carlo: draw from the latent
        posterior, exponentiate, normalize across classes, then average. The
        predicted label is class 1 iff the averaged class-1 probability is
        > `threshold`. At the default 0.5 this is exactly the argmax of the
        averaged probabilities (ties to class 0), i.e. the Bayes decision under
        the posterior predictive, and the same rule rf_predict applies to RF.
        Any other value is an operating-point choice.

        Two changes from the earlier version, both deliberate:

          - The label used to come from `dist.loc.max(0)[1]`, the argmax of the
            LATENT posterior mean. That is argmax_c E[f_c], while the reported
            probability is E[normalize(exp f)_c]. Those are different
            functionals (Jensen's inequality) and they disagree wherever the
            posterior is wide, which put ~28% of MOE UNDER RBF predictions on
            the opposite side of 0.5 from their own reported probability. The
            hard label and the probability now agree by construction, so
            recall/specificity/MCC and ROC-AUC describe the same classifier.

          - The old `compute_uq=False` path normalized `observed_pred.mean`, a
            latent mean in log-Dirichlet-parameter space. It is mostly
            negative, so `clamp_min(1e-12)` flattened it and the normalization
            returned ~0.5; any ROC-AUC from that path was not a real ROC-AUC.
            The path is removed: probabilities always come from the MC
            average. The real cost in the k-fold loop was scoring the training
            set on every fit, which `gp_models(score_train=False)` now skips.

        Args:
            input (torch.Tensor): The input data for making predictions.
            n_samples (int): Number of Monte Carlo draws.
            threshold (float): Decision threshold applied to the class-1
                probability. Default 0.5.
            mc_seed (int, optional): Seeds the MC draw for reproducibility.

        Returns:
            class_pred (torch.Tensor): Predicted labels, [n_points].
            probabilities (torch.Tensor): MC-averaged class probabilities, [num_classes, n_points].
            prob_stds (torch.Tensor): Std of the MC class probabilities,
                [num_classes, n_points]. This is the GP uncertainty (UQ) measure.
            entropy (torch.Tensor): Predictive entropy, [n_points].
            prob_se (torch.Tensor): Monte Carlo standard error of the averaged
                probabilities, prob_stds / sqrt(n_samples), [num_classes, n_points].
                Numerical noise of the estimate, not model uncertainty; it
                shrinks as n_samples grows. Predictions within ~2 prob_se of the
                threshold have labels set by the RNG as much as by the model.
        """
        self.model.eval()
        self.likelihood.eval()
        if mc_seed is not None:
            torch.manual_seed(mc_seed)

        with gpytorch.settings.fast_pred_var(), gpytorch.settings.cholesky_jitter(self.cholesky_jitter), torch.no_grad(), warnings.catch_warnings():
            # In this workflow we intentionally score the training inputs after fitting.
            warnings.simplefilter("ignore", GPInputWarning)
            warnings.simplefilter("ignore", NumericalWarning)
            dist = self.model(input)

            samples = dist.sample(torch.Size((n_samples,))).exp()
            normalized = samples / samples.sum(-2, keepdim=True)
            probabilities = normalized.mean(0)
            prob_stds = normalized.std(0)
            prob_se = prob_stds / (float(n_samples) ** 0.5)

            # Label from the probability, so the hard label and every
            # threshold-free metric describe the same classifier. Two classes
            # only: a single threshold has no meaning otherwise.
            if probabilities.shape[0] != 2:
                raise ValueError(f"expected two classes, got {probabilities.shape[0]}")
            class_pred = (probabilities[1] > threshold).long()

            probs_safe = probabilities.clamp_min(1e-12)
            entropy = -(probs_safe * probs_safe.log()).sum(dim=0)

        return class_pred, probabilities, prob_stds, entropy, prob_se

    def gp_results(self, x_input, y_true, n_samples=DEFAULT_N_SAMPLES, threshold=0.5,
                   printout=True, mc_seed=None):
        """
        Calculate evaluation metrics and per-sample predictions.

        Args:
            x_input (torch.Tensor): The input data features.
            y_true (torch.Tensor or numpy.ndarray): The true labels for the input data.
            n_samples (int): Number of Monte Carlo draws.
            threshold (float): Decision threshold on the class-1 probability.
            printout (bool): Whether to print the evaluation metrics.
            mc_seed (int, optional): Seeds the MC draw.
        Returns:
            (metrics_dict, pred_dict)
        """
        class_pred, probabilities, prob_stds, entropy, prob_se = self.predict(
            x_input,
            n_samples=n_samples,
            threshold=threshold,
            mc_seed=mc_seed,
        )
        y_pred = class_pred.detach().cpu().numpy()
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy().reshape(-1)
        probs_np = to_numpy(probabilities)
        prob_stds_np = to_numpy(prob_stds)
        entropy_np = to_numpy(entropy)
        prob_se_np = to_numpy(prob_se)

        pred_prob_class0 = probs_np[0, :]
        pred_prob_class1 = probs_np[1, :]
        pred_prob_std_class1 = prob_stds_np[1, :]
        prob_se_class1 = prob_se_np[1, :]

        # Should be exactly zero now. Kept as a live assertion so any future
        # change that decouples the label from the probability is caught here
        # rather than in the results tables.
        n_disagree = int(((pred_prob_class1 > threshold).astype(int) != y_pred).sum())
        if n_disagree:
            raise AssertionError(
                f"{n_disagree} labels disagree with (pred_prob_class1 > {threshold}); "
                f"the label and the probability have been decoupled again."
            )

        pred_type = prediction_type(y_true, y_pred)

        metrics_dict = calculate_binary_classification_metrics(
            y_true,
            y_pred,
            auc_input=pred_prob_class1,
            include_counts=True,
        )
        # How many labels are inside Monte Carlo noise of the boundary.
        metrics_dict['threshold'] = float(threshold)
        metrics_dict['n_prob_fragile'] = int(
            (np.abs(pred_prob_class1 - threshold) < 2 * prob_se_class1).sum())
        metrics_dict['frac_prob_fragile'] = float(
            metrics_dict['n_prob_fragile'] / max(len(pred_prob_class1), 1))
        metrics_dict['n_mc_samples'] = int(n_samples)

        if printout:
            print_metrics(metrics_dict)

        pred_dict = {
            'true_label': y_true,
            'prediction': y_pred,
            'pred_prob_class0': pred_prob_class0,
            'pred_prob_class1': pred_prob_class1,
            'pred_prob_std_class1': pred_prob_std_class1,
            'prob_se_class1': prob_se_class1,
            'pred_entropy': entropy_np,
            'prediction_type': pred_type
        }

        return metrics_dict, pred_dict


def make_torch_tens_float(df=None, subsets=['train', 'test'], nonfeat_cols=None):
    '''Convert a pandas DataFrame into PyTorch tensors for training and testing.

    Feature columns are taken in DataFrame order and validated by
    feature_columns(), which raises on leaked label columns and on non-numeric
    columns. The returned dict carries an extra 'feature_names' key so callers
    can persist the exact feature list alongside the fitted model; loading a
    model whose stored width disagrees with a later dataset then fails loudly
    instead of silently.

    Args:
        df (pd.DataFrame): The input DataFrame containing the data.
        subsets (list): Which `subset` values to extract.
        nonfeat_cols (list): Column names that are not features.

    Returns:
        dict: {subset: (X_tensor, y_tensor)} plus 'feature_names'.
    '''
    if df is None or nonfeat_cols is None:
        raise ValueError("Both 'df' and 'nonfeat_cols' must be provided.")

    feat_cols = feature_columns(df, nonfeat_cols)

    tensor_dict = {}
    for subset in subsets:
        if subset not in df['subset'].unique():
            raise ValueError(f"Subset '{subset}' not found in the DataFrame. Available subsets: {df['subset'].unique()}")
        temp_df = df[df['subset'] == subset]
        X_df = temp_df[feat_cols]
        y_df = temp_df['active']
        x_temp = X_df.to_numpy().astype("double")
        y_temp = y_df.to_numpy().flatten().astype("double")
        X_tensor = torch.as_tensor(x_temp, dtype=torch.float32)
        y_tensor = torch.as_tensor(y_temp, dtype=torch.float32)
        tensor_dict[subset] = (X_tensor, y_tensor)

    tensor_dict['feature_names'] = feat_cols
    return tensor_dict


@timing
def gp_models(trainX, trainy, testX, testy, kernal, n_iterations=300,
              n_samples=DEFAULT_N_SAMPLES, threshold=0.5, printout=False,
              random_state=42, score_train=True, lengthscale_init=None):
    """
    Train a Dirichlet Gaussian Process model and evaluate it.

    Args:
        trainX (torch.Tensor): The training data features.
        trainy (torch.Tensor): The training data labels.
        testX (torch.Tensor): The test data features.
        testy (torch.Tensor): The test data labels.
        kernal (str): 'GP_M' or 'GP_RBF'.
        lengthscale_init (None, float or 'median'): starting value of the kernel lengthscale.
            None keeps GPyTorch's default (softplus(0) = 0.693). 'median' starts at the median pairwise
            Euclidean distance of (a seeded subsample of up to 1000 of) the training inputs. The default start is far
            below the distances between 2048-bit fingerprints or scaled descriptors, and the RBF kernel can then fail
            to move off it (fit_lengthscale_final stays at fit_lengthscale_init, noise grows, AUC near 0.5).
        n_iterations (int): Adam steps. Default 300.
        n_samples (int): Monte Carlo draws for prediction.
        threshold (float): Decision threshold on the class-1 probability.
        printout (bool): Print metrics.
        random_state (int): Seeds torch and numpy, and the MC draws.
        score_train (bool): Whether to also score the training inputs. Set
            False in the k-fold loop: the training-set metrics are discarded
            there, and scoring a 2400-row SMOTE training set is far more
            expensive than scoring a ~250-row validation fold. This, not the
            MC sampling, was the k-fold bottleneck.

    Returns:
        model, likelihood, train_metrics, test_metrics, train_preds, test_preds
        (train_metrics and train_preds are None when score_train=False)
    """

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    likelihood = DirichletClassificationLikelihood(trainy.long(), learn_additional_noise=True)
    if lengthscale_init == 'median':
        # median pairwise Euclidean distance of (a subsample of) the training inputs
        idx = torch.randperm(len(trainX), generator=torch.Generator().manual_seed(random_state))[:1000]
        lengthscale_init = torch.pdist(trainX[idx]).median().item()
        print(f'lengthscale init (median pairwise distance): {lengthscale_init:.3f}')
    model = DirichletGPModel(trainX, likelihood.transformed_targets, likelihood,
                             num_classes=likelihood.num_classes, kernal=kernal, lengthscale_init=lengthscale_init)
    trainer = Trainer(model, likelihood, n_iterations)
    trainer.train(trainX)

    if score_train:
        train_metrics, train_preds = trainer.gp_results(
            trainX, trainy, n_samples=n_samples, threshold=threshold,
            printout=printout, mc_seed=random_state)
    else:
        train_metrics, train_preds = None, None

    test_metrics, test_preds = trainer.gp_results(
        testX, testy, n_samples=n_samples, threshold=threshold,
        printout=printout, mc_seed=random_state)

    # Attach convergence diagnostics so the runner can persist them.
    test_metrics.update({f"fit_{k}": v for k, v in trainer.fit_diagnostics().items()})

    return model, likelihood, train_metrics, test_metrics, train_preds, test_preds
