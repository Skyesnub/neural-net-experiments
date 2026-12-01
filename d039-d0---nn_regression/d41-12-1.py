# DAY 41: ACTIVATION DISTRIBUTION REPRESENTATION

import numpy as np
import matplotlib.pyplot as plt

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print("Current Working Directory:", os.getcwd()) # binding the working directory to smallest folder the python file is in
# this will make it so it should work both in terminal and vsCode when i have neural-net-exp open

import warnings

# Suppress only runtime warnings
warnings.filterwarnings('ignore', category=RuntimeWarning) # warnings are annoying and they dont seem to be affecting stuff rn

X = np.random.uniform(1, 10, (1000, 2))

"""y = (
    X[:, 0] / X[:, 1]
    + 10
    #+ np.random.normal(0, 2, 1000)
)
# new nonlinear relationship, x1/x2 + 10 + noise
# should be good to test how the nn will perform"""

y = (
    np.sin(X[:, 0]) * X[:, 1]**2
    + 10
) # more complex relationship to see if it works here
# no noise, because it will be easier to see if it is doing good

indices = np.arange(len(X))
np.random.shuffle(indices)

X = X[indices]
y = y[indices] # shuffling dataset

train_size = len(X) // 10 * 8

testing_X = X[train_size:]
testing_y = y[train_size:]

y = y[:train_size]
X = X[:train_size]

weights = np.zeros((X.shape[1],5)) # X.shape[1] is the amount of conditions there are

mean = X.mean(axis=0)
std = X.std(axis=0) # for normalizing

X_normalized = (X - mean) / std

x1_values = np.linspace(0, 10, 100)
x2_values = np.linspace(0, 10, 100)
x1_grid, x2_grid = np.meshgrid(x1_values, x2_values)
X_grid = np.column_stack((
    x1_grid.ravel(),
    x2_grid.ravel()
)) # creating a grid of 10000 possible combinations of x values that will each be passed into the neural network

X_grid_normalized = (X_grid - mean) / std

print(X_grid.shape)

def mse(y_true, y_pred):
    return np.mean((y_true-y_pred)**2)

def mae(y_true, y_pred):
    print(y_true.shape, y_pred.shape)
    return np.mean(np.abs(y_true-y_pred))

def softmax(x):
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)
# not really memorizing this formula stuff either

def relu(x):
    return np.maximum(0, x)

n=X.shape[0]
b = np.zeros(3)

def nn_regression(layer_sizes, iterations, X, y, learning_rate, lambda_, dropout_rate):
    n = X.shape[0]
    y = y.reshape(-1, 1) # reshaping y so that it has a shape of (n,1)
    # this is more of a numpy broadcasting thing

    weights = []
    biases = []
    weight_gradients = []
    bias_gradients = []

    for i in range(len(layer_sizes)-1):
        weights.append(np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2/layer_sizes[i])) # using the pattern mentioned above here
        biases.append(np.zeros(layer_sizes[i+1])) # num_neurons corresponds to layer_sizes[i+1]
        # he initialization also, and biases now to 0, to hopefully stop nn from exploding with massive nn

        weight_gradients.append(0)
        bias_gradients.append(0)

    for i in range(iterations):
        activation = X

        activations_lst = [X] # initialized with X, because X is part of the activations
        logits_lst = []
        dropout_mask_lst = []

        # hidden layers
        for j in range(len(layer_sizes) - 2):
            logits = activation @ weights[j] + biases[j]
            logits_lst.append(logits)
            activation = relu(logits)

            mask = (np.random.rand(*activation.shape) > dropout_rate) / (1-dropout_rate)
            # creates boolean matrix of true and false, which == 1s and 0s so i can multiply with the activation
            # dividing by 1-dropout rate makes it so the average activation stays the same because the neurons that aren't
            # killed by the mask will grow larger for that iteration

            dropout_mask_lst.append(mask)
            activation = activation * mask
            # this removes the dropped out neurons and makes the non dropped out ones smaller

            activations_lst.append(activation)
            

        # output (will now only be one single value per val in X, instead of an array of vals)
        output = activation @ weights[-1] + biases[-1]

        concatenated_weights = np.array(weights[0].flatten())
        # this is all kinda chaos but its just so that i can find the mean of the weights
        # this was all only for the loss printing

        loss = mse(y, output)

        if i % 100 == 0:
            print("iteration:", i, "loss:", loss, "max weight", np.max(concatenated_weights))

        # backwards pass
        # backprop actually remained almost entirely unchanged, except for the error, because now it is just the gradient of the numerical
        # error rather than just the error of the probabilities

        # OUTPUT
        error = 2 * (output - y) / n

        weight_gradients = [None] * len(weights)
        bias_gradients = [None] * len(biases)

        for k in range(len(layer_sizes)-2):
            weight_gradient = activations_lst[-k-1].T @ error

            weight_gradient += lambda_ * weights[-k-1]
            # L2 regularization, will push the weights to be closer towards 0.
            # if the weight is large, then the gradient for that weight will be large too
            # when subtraction happens, it will be closer to 0
            # vice versa if its large in the negative direction

            bias_gradient = np.sum(error, axis=0)

            hidden_error = error @ weights[-k-1].T

            relu_gradient = (logits_lst[-k-1] > 0)
            dropout_gradient = dropout_mask_lst[-k-1]

            hidden_gradient = hidden_error * relu_gradient * dropout_gradient

            error = hidden_gradient

            weight_gradients[-k-1] = weight_gradient
            bias_gradients[-k-1] = bias_gradient

        bias_gradient = (
            1/n
        ) * np.sum(error, axis=0)

        weight_gradients[0] = (1/n) * X.T @ error
        weight_gradients[0] += lambda_ * weights[0] # forgot about this part, that meant l2 regularization wasn't getting to this part
        # (the first layer)
        bias_gradients[0] = bias_gradient

        for l in range(len(weights)):
            weights[l] -= learning_rate * weight_gradients[l]
            biases[l] -= learning_rate * bias_gradients[l]
    return (weights, biases)

def test_nn_regression(weights, biases, X, y):
    y = y.reshape(-1, 1) # reshaping the y because right now its a matrix of (200,) when the predictions are (200,1)
    # this messes up my MAE, and this is also the exact same thing i did in nn_multiple_hidden_layers anyway so that it wouldnt
    # mess up MSE

    # just if something weird happened
    if len(weights) != len(biases):
        raise ValueError(
            f"Length of weights and biases do not match, "
            f"{len(weights)} != {len(biases)}"
        )

    activation = X

    # hidden layer forward propogation
    for i in range(len(weights)-1):
        logits = activation @ weights[i] + biases[i]

        activation = relu(logits)

    # output
    output = activation @ weights[-1] + biases[-1]
    # now, the output is simply just the output logit because we don't need to do softmax and stuff

    activation = X

    for i in range(len(weights)-1):
        logits = activation @ weights[i] + biases[i]
        activation = relu(logits)

        print("Layer:", i)
        print("Mean:", activation.mean())
        print("Std:", activation.std())
        print("Min:", activation.min())
        print("Max:", activation.max())

        print(activation[0])
        print(len(activation))
    """
    this examines the inner hidden layers to see what exactly is going on with them
    in the very first layer (largest layer), the numbers are relatively low with a mean of 0.5 and std of 0.9
    in the 2nd layer (2nd largest layer), the numbers get larger with a mean of ~ 1 and a std of ~ 1.4
    in the 3rd layer (smallest hidden layer), the numbers become even larger, mean 2 and std 4, with a max activation of 27
    """

    test_mae = mae(y, output)
    return test_mae, y, output # maybe accuracy isnt the right term?

def analyze_neuron_activation(weights, biases, X, layer, neuron_num):
    activations = []
    activation = X

    for i in range(len(weights) - 1):
        logits = activation @ weights[i] + biases[i]
        activation = relu(logits)

        activations.append(activation)
        # adding all the activations to a list

    neuron = activations[layer][:, neuron_num]
    # this examines the activation of the first hideen layer of the first neuron
    # activations[0] = first hidden layer
    # [:, 0] = first neuron

    plt.imshow(
    neuron.reshape(100, 100),
    extent=[0, 10, 0, 10],
    origin="lower",
    aspect="auto"
    )
    

    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.colorbar(label="Neuron activation")
    plt.title(f"hidden layer {layer+1}, neuron {neuron_num}")
    plt.show()
    # creates a heat map of the neuron activation, allows us to understand when each neuron is being activated based on
    # the values of x1 amd x2
    """
    some neurons sometimes have very concentrated and specific times when they activate, like for one example
    around 8.8,6.1 that was the only place where that neuron would activate
    """

testing_X_normalized = (testing_X - mean) / std

weights, biases = nn_regression([2,64,32,16,8,1], 10000, X_normalized, y, 0.0002, 0, 0)

"the network depth is definitely the more important thing with the sin relationship,"
"[2,32,1] consistently performed quite poorly, "
"[2,8,8,1] performs decently but has inconsistencies, "
"[2,32,16,8,1] produces a very low amount of loss (3x less than [2,8,8,1])"

# made this loop so now it can analyze each neuron in a hidden layer
for i in range(16):
    analyze_neuron_activation(weights, biases, X_grid_normalized, 2, i)
"""
as you go earlier into the layers, the activation relations get less complicated, it can be a vertical line
as you go later into the layers, the activation relations get more complicated, it can be a strange pattern
it can also be multiple isolated separate x1,x2 pairs that both produce high activations
it's quite interesting to see how all these neurons respond to different x1,x2 pairs
"""


test_mae, y, output = test_nn_regression(weights, biases, testing_X_normalized, testing_y)

print(f"MAE: {test_mae}")

plt.plot(y,output)
#plt.show()