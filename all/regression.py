import os
import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import RandomizedSearchCV
import pymc as pm
import arviz as az
from itertools import product
import torch
from torch import nn
from torch.nn import functional as F
from typing import Callable
from torch import optim

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

np.random.seed(42)
torch.manual_seed(42)

'''
training_data = np.loadtxt("regression_train.txt")



X_train = training_data[:,:-1]

y_train = training_data[:,-1]



scaler = StandardScaler().fit(X_train)

X_scaled = scaler.transform(X_train)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_train, test_size=0.3, random_state=42)
print('Training set size:', len(X_train))
print('Test set size:', len(X_test))


model = LinearRegression()

model.fit(X_train, y_train)

MSE_train = (mean_squared_error(y_train, model.predict(X_train)))
print("Train MSE Linear Regression: ", round(MSE_train, 2))

MSE_test = (mean_squared_error(y_test, model.predict(X_test)))
print("Test MSE Linear Regression: ", round(MSE_test, 2))

poly = PolynomialFeatures(degree=2, include_bias=False)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model.fit(X_train_poly, y_train)

y_test_pred = model.predict(X_test_poly)

MSE_train = (mean_squared_error(y_train, model.predict(X_train_poly)))
print("Train MSE Polynomial Regression: ", round(MSE_train, 2))

MSE_test = (mean_squared_error(y_test, y_test_pred))
print("Test MSE Polynomial Regression: ", round(MSE_test, 2))

# neural network regression using PyTorch

X_train_nn, X_validation, y_train_nn, y_validation = train_test_split(X_train, y_train, test_size=0.2, random_state=42)


X_train_nn = torch.tensor(X_train_nn, dtype=torch.float32)
y_train_nn = torch.tensor(y_train_nn, dtype=torch.float32).reshape(-1, 1)
X_test_nn = torch.tensor(X_test, dtype=torch.float32)
y_test_nn = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

X_validation = torch.tensor(X_validation, dtype=torch.float32)
y_validation = torch.tensor(y_validation, dtype=torch.float32).reshape(-1,1)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

class MLP(nn.Module):
    def __init__(self,  input_size:int, hidden_layer_size: int, output_size:int, activation_fn: Callable[[torch.Tensor], torch.Tensor] = F.tanh):
        super().__init__()
        self.l1 = nn.Linear(input_size, hidden_layer_size)
        self.l2 = nn.Linear(hidden_layer_size,hidden_layer_size)
        self.l3 = nn.Linear(hidden_layer_size, output_size)
        self.activation_fn = activation_fn

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.l1(inputs)
        x = self.activation_fn(x)
        x = self.l2(x)
        x = self.activation_fn(x)
        x = self.l3(x)
        return x

feature_count = 3
hidden_layer = 16
output_size = 1

nn_model = MLP(feature_count, hidden_layer, output_size)

logits = nn_model.forward(X_train_nn)
print(logits.shape)

loss_function = nn.MSELoss()
#loss = loss_function(logits, y_train_nn)

#loss.backward()
train_losses = []
val_losses = []

optimizer = optim.Adam(nn_model.parameters(), lr = 0.001, weight_decay=0.01)
#optimizer = optim.SGD(nn_model.parameters(), lr = 0.05)
loss_vals_before = []

best_loss = sys.float_info.max
delta = 0
patience = 50
best_epoch = 0

for epoch in range(1, 1500):
    nn_model.train()
    optimizer.zero_grad()
    logits = nn_model.forward(X_train_nn)
    loss = loss_function(logits, y_train_nn)
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        this_loss = loss_function(nn_model(X_validation), y_validation).item()

    train_losses.append(loss.item())
    val_losses.append(this_loss)

    if (epoch%100 == 0 or epoch==1499):
        print("epoch: {}, loss: {:5.5f}".format(
                epoch,
                loss.item()
            ))
        loss_vals_before.append(loss.item())

    
    if this_loss < best_loss:
        best_loss = this_loss
        best_epoch = epoch
        delta = 0
    else :
        delta += 1

        if delta >= patience:
            print("Early stopping triggered")
            break
    

nn_model.eval()
with torch.no_grad():   
    test_mse = loss_function(nn_model(X_test_nn), y_test_nn).item()

with torch.no_grad():   
    train_mse = loss_function(nn_model(X_train_nn), y_train_nn).item()

print(f'Final Training MSE (PyTorch): {train_mse:.4f}')
print(f'Final Testing MSE (PyTorch): {test_mse:.4f}')


# Bayesian regression using PyMC

print(X_train.shape)

num_samples = 1000
bayesian_model = pm.Model()

with bayesian_model:
    # define priors 

    w0 = pm.Normal('w0', mu=0, sigma=10)
    w1 = pm.Normal('w1', mu=0, sigma=10)
    w2 = pm.Normal('w2', mu=0, sigma=10)
    w3 = pm.Normal('w3', mu=0, sigma=10)
    sigma = pm.Uniform('sigma', lower=0, upper=20)

    y_est = w0 + w1 * X_train[:, 0] + w2 * X_train[:, 1] + w3 * X_train[:, 2]

    likelihood = pm.Normal('y', mu=y_est, sigma=sigma, observed=y_train)

    sampler = pm.NUTS()

    idata = pm.sample(num_samples, step=sampler, progressbar=True)

#pc = az.plot_trace_dist(idata, compact=False)
#pc.show()

w0_est = idata.posterior['w0'].mean().item()
w1_est = idata.posterior['w1'].mean().item()
w2_est = idata.posterior['w2'].mean().item()
w3_est = idata.posterior['w3'].mean().item()

def predict(X):
    return w0_est + w1_est * X[:, 0] + w2_est * X[:, 1] + w3_est * X[:, 2]

y_train_pred = predict(X_train)
y_test_pred = predict(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

print("Bayesian Linear Regression Training MSE:", train_mse)
print("Bayesian Linear Regression Testing MSE:", test_mse)


# Bayesian polynomial regression

num_features = X_train_poly.shape[1]
samples = 1000

with pm.Model() as bayesian_poly_model:

    w0 = pm.Normal('w0', mu=0, sigma=20)
    w = pm.Normal('w', mu=0, sigma=20, shape=num_features)
    sigma = pm.Uniform('sigma', lower=0, upper=20)

    y_est = w0 + pm.math.dot(X_train_poly, w)

    likelihood = pm.Normal('y', mu=y_est, sigma=sigma, observed=y_train)

    idata_poly = pm.sample(samples, tune=1000, chains=4, step=pm.NUTS(), progressbar=True)

w0_est = idata_poly.posterior['w0'].mean().item()
w_est = idata_poly.posterior['w'].mean(dim=['chain', 'draw']).values

def predict_poly(X):
    return w0_est + np.dot(X, w_est)

y_train_pred = predict_poly(X_train_poly)
y_test_pred = predict_poly(X_test_poly)

print("Bayesian Polynomial Regression Training MSE:", mean_squared_error(y_train, y_train_pred))
print("Bayesian Polynomial Regression Testing MSE:", mean_squared_error(y_test, y_test_pred))

#pc = az.plot_trace_dist(idata_poly, compact=False)
#pc.show()
'''



class MLP(nn.Module):
    def __init__(self,  input_size:int, hidden_layer_size: int, output_size:int, activation_fn: Callable[[torch.Tensor], torch.Tensor] = F.tanh):
        super().__init__()
        self.l1 = nn.Linear(input_size, hidden_layer_size)
        self.l2 = nn.Linear(hidden_layer_size,hidden_layer_size)
        self.l3 = nn.Linear(hidden_layer_size, output_size)
        self.activation_fn = activation_fn

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.l1(inputs)
        x = self.activation_fn(x)
        x = self.l2(x)
        x = self.activation_fn(x)
        x = self.l3(x)
        return x

def main():

    training_data = np.loadtxt("regression_train.txt")

    X_train = training_data[:,:-1]
    y_train = training_data[:,-1]

    testing_data = np.loadtxt(sys.argv[1])

    X_test = testing_data[:,:-1]
    y_test = testing_data[:,-1]

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)

    X_test = scaler.transform(X_test)

    model = LinearRegression()

    poly = PolynomialFeatures(degree=2, include_bias=False)

    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    model.fit(X_train_poly, y_train)

    y_test_pred = model.predict(X_test_poly)
    mse_linear_regression = mean_squared_error(y_test, y_test_pred)
    print(f"MSE for linear regression is {mse_linear_regression}")

    X_train_nn, X_validation, y_train_nn, y_validation = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    X_train_nn = torch.tensor(X_train_nn, dtype=torch.float32)
    y_train_nn = torch.tensor(y_train_nn, dtype=torch.float32).reshape(-1, 1)
    X_test_nn = torch.tensor(X_test, dtype=torch.float32)
    y_test_nn = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

    X_validation = torch.tensor(X_validation, dtype=torch.float32)
    y_validation = torch.tensor(y_validation, dtype=torch.float32).reshape(-1,1)

    feature_count = 3
    hidden_layer = 16
    output_size = 1

    nn_model = MLP(feature_count, hidden_layer, output_size)

    loss_function = nn.MSELoss()

    optimizer = optim.Adam(nn_model.parameters(), lr = 0.001, weight_decay=0.01)

    best_loss = sys.float_info.max
    delta = 0
    patience = 50
    best_epoch = 0

    for epoch in range(1, 1500):
        logits = nn_model.forward(X_train_nn)
        optimizer.zero_grad()
        loss = loss_function(logits, y_train_nn)
        loss.backward()
        optimizer.step()

        nn_model.eval()
        with torch.no_grad():
            this_loss = loss_function(nn_model(X_validation), y_validation).item()

        
        if this_loss < best_loss:
            best_loss = this_loss
            delta = 0
        else :
            delta += 1

            if delta >= patience:
                break
        

        optimizer.zero_grad()

    nn_model.eval()
    with torch.no_grad():   
        test_mse = loss_function(nn_model(X_test_nn), y_test_nn).item()

    print(f"MSE for neural network is {test_mse}")


    num_features = X_train_poly.shape[1]
    samples = 1000

    with pm.Model() as bayesian_poly_model:

        w0 = pm.Normal('w0', mu=0, sigma=20)
        w = pm.Normal('w', mu=0, sigma=20, shape=num_features)
        sigma = pm.Uniform('sigma', lower=0, upper=20)

        y_est = w0 + pm.math.dot(X_train_poly, w)

        likelihood = pm.Normal('y', mu=y_est, sigma=sigma, observed=y_train)

        idata_poly = pm.sample(samples, tune=1000, chains=4, step=pm.NUTS(), progressbar=True)


if __name__ == "__main__":
    main()
    