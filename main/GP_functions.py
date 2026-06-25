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
    """

    def __init__(self, train_x, train_y, likelihood, num_classes,kernal):
        super(DirichletGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean(batch_shape=torch.Size((num_classes,)))
        if kernal == 'matern': 
            self.covar_module = ScaleKernel(MaternKernel(nu=0.5, batch_shape=torch.Size((num_classes,))),
                batch_shape=torch.Size((num_classes,))
            )
        elif kernal == 'RBF': 
            self.covar_module = ScaleKernel(
            RBFKernel(batch_shape=torch.Size((num_classes,))),
            batch_shape=torch.Size((num_classes,)),)

        else:
            raise ValueError(f"Invalid kernel type: {kernal}. Supported kernels are 'matern' and 'RBF'.") 
        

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
    
    def __init__(self,model, likelihood, iterations): 
        self.model = model
        self.likelihood = likelihood 
        smoke_test = ('CI' in os.environ)
        self.n_iterations = 2 if smoke_test else iterations
        self.cholesky_jitter = 1e-5
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        self.loss_fn = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        

    def train(self, train_x): 
        self.model.train()
        self.likelihood.train()
        for i in range(self.n_iterations+1): 
            self.optimizer.zero_grad()
            with gpytorch.settings.cholesky_jitter(self.cholesky_jitter):
                output = self.model(train_x)
                loss = -self.loss_fn(output, self.likelihood.transformed_targets).sum()
            loss.backward()
            if (i%100==0): 
                print('Iter %d/%d - Loss: %.3f   lengthscale: %.3f   noise: %.3f' % (
                    i + 1, self.n_iterations, loss.item(),
                    self.model.covar_module.base_kernel.lengthscale.mean().item(),
                    self.model.likelihood.second_noise_covar.noise.mean().item()
                ))
            self.optimizer.step() 


    def predict(self, input, n_samples=256, compute_uq=True): 
        """
        Make predictions using the GP model.

        Args:
            input (torch.Tensor): The input data for making predictions.
            n_samples (int): Number of Monte Carlo samples for probability estimation.
            compute_uq (bool): Whether to run MC sampling for UQ outputs.
        
        Returns:
            observed_pred (gpytorch.distributions.MultivariateNormal): The predicted distribution considering the likelihood.
            pred_means (torch.Tensor): The means of the predicted distributions.
            class_pred (torch.Tensor): The predicted class labels.
            probabilities (torch.Tensor): MC-averaged class probabilities, shape [num_classes, n_points].
            prob_stds (torch.Tensor): Std of MC class probabilities, shape [num_classes, n_points].
            entropy (torch.Tensor): The entropy of the predicted class probabilities, shape [n_points].
        """
        self.model.eval()
        self.likelihood.eval()

        with gpytorch.settings.fast_pred_var(), gpytorch.settings.cholesky_jitter(self.cholesky_jitter), torch.no_grad(), warnings.catch_warnings():
            # In this workflow we intentionally score the training inputs after fitting.
            warnings.simplefilter("ignore", GPInputWarning)
            warnings.simplefilter("ignore", NumericalWarning)
            dist = self.model(input)     # output distribution
            observed_pred = self.likelihood(dist)    # likelihood predictions mean and var
            class_pred = dist.loc.max(0)[1]
            if compute_uq:
                samples = dist.sample(torch.Size((n_samples,))).exp()
                normalized = samples / samples.sum(-2, keepdim=True)
                probabilities = normalized.mean(0)
                prob_stds = normalized.std(0)
            else:
                mean_probs = observed_pred.mean.clamp_min(1e-12)
                probabilities = mean_probs / mean_probs.sum(dim=0, keepdim=True)
                prob_stds = torch.full_like(probabilities, float("nan"))
            
            # predictive entropy
            probs_safe= probabilities.clamp_min(1e-12)
            entropy = -(probs_safe * probs_safe.log()).sum(dim=0)

        return class_pred, probabilities, prob_stds, entropy
    

    def gp_results(self, x_input, y_true, n_samples=256, compute_uq=True, printout=True): 
        """
        Calculate evaluation metrics and print results.

        Args:
            x_input (torch.Tensor): The input data features.
            y_true (torch.Tensor or numpy.ndarray): The true labels for the input data.
            n_samples (int): Number of Monte Carlo samples for probability estimation.
            compute_uq (bool): Whether to run MC sampling for UQ outputs.
            printout (bool): Whether to print the evaluation metrics.
        Returns:
            dict: A dictionary containing evaluation metrics and confusion matrix components.
        """
        class_pred, probabilities, prob_stds, entropy = self.predict(
            x_input,
            n_samples=n_samples,
            compute_uq=compute_uq,
        )
        y_pred = class_pred.detach().cpu().numpy()
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy().reshape(-1)
        probs_np = to_numpy(probabilities)
        prob_stds_np = to_numpy(prob_stds)
        entropy_np = to_numpy(entropy)

        pred_prob_class0 = probs_np[0, :]
        pred_prob_class1 = probs_np[1, :]
        pred_prob_std_class1 = prob_stds_np[1, :]

        pred_type = prediction_type(y_true, y_pred)

        metrics_dict = calculate_binary_classification_metrics(
            y_true,
            y_pred,
            auc_input=pred_prob_class1,
            include_counts=True,
        )
        
        if printout:
            print_metrics(metrics_dict)
        
        pred_dict = {
            'true_label': y_true,
            'prediction': y_pred,
            'pred_prob_class0': pred_prob_class0,
            'pred_prob_class1': pred_prob_class1,
            'pred_prob_std_class1': pred_prob_std_class1,
            'pred_entropy': entropy_np,
            'prediction_type': pred_type
        }
        
        return metrics_dict, pred_dict


def make_torch_tens_float(df=None, nonfeat_cols=None): 
    '''Convert a pandas DataFrame into PyTorch tensors for training and testing.

    Args:
        df (pd.DataFrame): The input DataFrame containing the data.
        nonfeat_cols (list): A list of column names that are not features (e.g., identifiers, labels).  

    Returns:
        trainX (torch.Tensor): The training data features as a PyTorch tensor.
        trainy (torch.Tensor): The training data labels as a PyTorch tensor.
        testX (torch.Tensor): The test data features as a PyTorch tensor.
        testy (torch.Tensor): The test data labels as a PyTorch tensor.
    '''
    if df is None or nonfeat_cols is None:
        raise ValueError("Both 'df' and 'nonfeat_cols' must be provided.")
    
    train_df = df[df['subset'] == 'train']
    test_df = df[df['subset'] == 'test']
    
    trainX_df = train_df.drop(columns=nonfeat_cols)
    testX_df = test_df.drop(columns=nonfeat_cols)
    trainy_df = train_df['active']
    testy_df = test_df['active']

    train_x_temp = trainX_df.to_numpy().astype("double") # double 
    test_x_temp = testX_df.to_numpy().astype("double") #double 
    train_y_temp = trainy_df.to_numpy().flatten().astype("double") #double 
    test_y_temp = testy_df.to_numpy().flatten().astype("double") #double 
   
    trainX = torch.as_tensor(train_x_temp, dtype=torch.float32)
    trainy = torch.as_tensor(train_y_temp, dtype=torch.float32)
    testX = torch.as_tensor(test_x_temp, dtype=torch.float32)
    testy = torch.as_tensor(test_y_temp, dtype=torch.float32)
    
    return trainX, trainy, testX, testy

@timing
def gp_models(trainX, trainy, testX, testy, kernal, n_iterations=300, n_samples=256, compute_uq=True, printout=False, random_state=42):
    """
    Train a Dirichlet Gaussian Process model and save the training and test performance results.

    This function trains a Dirichlet GP model on the given training data, evaluates it on both the training
    and test data, and saves various performance metrics and predictions to pandas DataFrames.

    Args:
        trainX (torch.Tensor): The training data features.
        trainy (torch.Tensor): The training data labels.
        testX (torch.Tensor): The test data features.
        testy (torch.Tensor): The test data labels.
        kernal (str): The kernel function to use for the Gaussian Process.
        n_iterations (int, optional): The number of training iterations. Default is 300.
        n_samples (int, optional): The number of Monte Carlo samples for prediction. Default is 256.
        compute_uq (bool, optional): Whether to run MC sampling for UQ outputs. Default is True.

    Returns:
        model: fitted DirichletGPModel.
        likelihood: fitted DirichletClassificationLikelihood.
        train_metrics (dict): Scalar performance metrics for the training set.
        test_metrics (dict): Scalar performance metrics for the test set.
        train_preds (dict): Per-sample predictions and probabilities for the training set.
        test_preds (dict): Per-sample predictions and probabilities for the test set.
    """

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    likelihood = DirichletClassificationLikelihood(trainy.long(), learn_additional_noise=True)
    model = DirichletGPModel(trainX, likelihood.transformed_targets, likelihood, num_classes=likelihood.num_classes, kernal=kernal)
    trainer = Trainer(model, likelihood, n_iterations)
    trainer.train(trainX)
  
    train_metrics, train_preds = trainer.gp_results(trainX, trainy, n_samples=n_samples, compute_uq=compute_uq, printout=printout)
    test_metrics, test_preds = trainer.gp_results(testX, testy, n_samples=n_samples, compute_uq=compute_uq, printout=printout)

    return model, likelihood, train_metrics, test_metrics, train_preds, test_preds