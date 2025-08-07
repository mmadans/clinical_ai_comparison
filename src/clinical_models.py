import torch
import torch.nn as nn
import numpy as np
from xgboost import XGBClassifier
from skopt import BayesSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import warnings


def train_pytorch_model(X_train, y_train, X_test, y_test, n_epochs=2000, multiclass=False, print_epochs=False):
    """
    Train a simple PyTorch neural network for binary classification and return predictions for the test set.
    Args:
        X_train, y_train: Training data and labels (numpy arrays)
        X_test, y_test: Test data and labels (numpy arrays)
        n_epochs: Number of training epochs
        print_epochs: Whether to print loss every 50 epochs
    Returns:
        y_pred: Model predictions for X_test as a numpy array
    """
    X_train = torch.from_numpy(X_train.astype(np.float32))
    X_test = torch.from_numpy(X_test.astype(np.float32))

    D = X_train.shape[1]   

    if multiclass:
        y_train = torch.from_numpy(y_train.astype(np.int64).reshape(-1, 1)).squeeze()
        y_test = torch.from_numpy(y_test.astype(np.int64).reshape(-1, 1)).squeeze()

        model = nn.Sequential(
            nn.Linear(D, 110),
            nn.ReLU(),
            nn.Linear(110, 8)
        )
        criterion = nn.CrossEntropyLoss()
    else:
        y_train = torch.from_numpy(y_train.astype(np.float32).reshape(-1, 1))
        y_test = torch.from_numpy(y_test.astype(np.float32).reshape(-1, 1))

        model = nn.Sequential(
                nn.Linear(D, 1),
                nn.Sigmoid()
            )
        criterion = nn.BCELoss()
        
    optimizer = torch.optim.Adam(model.parameters())
    
    train_losses = np.zeros(n_epochs)
    test_losses = np.zeros(n_epochs)
    # Training loop
    for it in range(n_epochs):
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        outputs_test = model(X_test)
        loss_test = criterion(outputs_test, y_test)
        train_losses[it] = loss.item()
        test_losses[it] = loss_test.item()
        # Optionally print loss every 50 epochs
        if (it + 1) % 50 == 0 and print_epochs:
            print(f'Epoch {it+1}/{n_epochs}, Train Loss: {loss.item():.4f}, Test Loss: {loss_test.item():.4f}')

    # Get predictions for test set
    with torch.no_grad():
        y_pred = model(X_test)
        if multiclass:
            y_pred = torch.argmax(y_pred, axis=1).numpy()
        else:
            y_pred = y_pred.numpy()
        y_pred = np.round(y_pred)

    return y_pred


def train_xgb_model(X_train, y_train, X_test, multiclass=False):
    """
    Train an XGBoost classifier with Bayesian hyperparameter search and return predictions for the test set.
    Supports binary and multiclass classification.
    Args:
        X_train, y_train: Training data and labels (numpy arrays)
        X_test: Test data (numpy array)
        multiclass: If True, use multiclass classification. If False, use binary classification.
    Returns:
        y_pred: Model predictions for X_test as a numpy array
    """
    param_grid = {
        "n_estimators": (50, 500),
        "learning_rate": (0.01, 0.3, "log-uniform"),
        "max_depth": (3, 12),
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.5, 1.0),
        "reg_lambda": (1e-3, 10, "log-uniform"),
        "reg_alpha": (1e-3, 10, "log-uniform"),
        "gamma": (0, 1.0),
        "min_child_weight": (1, 10)
    }

    # Fit best model and get predictions
    if multiclass:
        num_classes = len(np.unique(y_train))
        model = XGBClassifier(objective='multi:softmax', num_class=num_classes)
    else:
        xgb = XGBClassifier(objective='binary:logistic')
        bayes_search = BayesSearchCV(
            estimator=xgb,
            search_spaces=param_grid,
            n_iter=50,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            random_state=42
        )
        bayes_search.fit(X_train, y_train.ravel())
        model = XGBClassifier(**bayes_search.best_params_)

    model.fit(X_train, y_train.ravel())
    y_pred = model.predict(X_test)
    return y_pred


def train_rf_model(X_train, y_train, X_test):
    """
    Train a Random Forest classifier with grid search hyperparameter tuning and return predictions for the test set.
    Supports binary and multiclass classification.
    Args:
        X_train, y_train: Training data and labels (numpy arrays)
        X_test: Test data (numpy array)
        multiclass: If True, use multiclass classification. If False, use binary classification.
    Returns:
        y_pred: Model predictions for X_test as a numpy array
    """
    rf = RandomForestClassifier()
    parameters = {
        'n_estimators':[5, 50 , 100],
        'max_depth': [2, 10, 20, None]
    }
    cv = GridSearchCV(rf, parameters, cv=5)
    cv.fit(X_train, y_train.ravel())
    # Fit best model and get predictions
    rf_model = RandomForestClassifier(
        n_estimators=cv.best_params_["n_estimators"],
        max_depth=cv.best_params_["max_depth"]
    )
    rf_model.fit(X_train, y_train.ravel())
    y_pred = rf_model.predict(X_test)
    return y_pred
