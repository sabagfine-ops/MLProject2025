# Omer Sabag Fine 314731654
# Gilad Ben Yehuda 315043935

import numpy as np

class SingleLayerNN:
    def __init__(self, input_size, output_size=1, learning_rate=0.01, init_method='normal'):
        """
        Initialize the single layer neural network.
        
        Args:
            input_size: Number of input features
            output_size: Number of output neurons (default 1 for binary classification)
            learning_rate: Step size for gradient descent
            init_method: 'normal' or 'uniform' for weight initialization
        """
        self.learning_rate = learning_rate
        self.input_size = input_size
        self.output_size = output_size
        
        # Initialize weights and bias
        if init_method == 'normal':
            self.weights = np.random.randn(input_size, 1) * 0.01
            self.bias = np.random.randn(1) * 0.01
        elif init_method == 'uniform':
            self.weights = np.random.uniform(-0.1, 0.1, (input_size, 1))
            self.bias = np.random.uniform(-0.1, 0.1, (1,))
        else:
            raise ValueError("Unknown initialization method. Use 'normal' or 'uniform'.")

    def sigmoid(self, z):
        """Sigmoid activation function."""
        return 1 / (1 + np.exp(-z))

    def forward(self, X):
        """
        Forward pass.
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            A: Activation (probabilities)
        """
        Z = np.dot(X, self.weights) + self.bias
        A = self.sigmoid(Z)
        return A

    def compute_loss(self, y_true, y_pred):
        """
        Compute binary cross-entropy loss.
        """
        m = y_true.shape[0]
        # Add a small epsilon to avoid log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = - (1/m) * np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss

    def backward(self, X, y_true, y_pred):
        """
        Compute gradients manually.
        
        Args:
            X: Input data
            y_true: True labels
            y_pred: Predicted probabilities
            
        Returns:
            dw: Gradient of weights
            db: Gradient of bias
        """
        m = X.shape[0]
        
        # Derivative of Loss w.r.t Z (dZ) for Cross Entropy + Sigmoid is (A - Y)
        dZ = y_pred - y_true
        
        # Gradients
        dw = (1/m) * np.dot(X.T, dZ)
        db = (1/m) * np.sum(dZ)
        
        return dw, db

    def train(self, X_train, y_train, X_test=None, y_test=None, epochs=1000):
        """
        Train the model using Gradient Descent.
        """
        train_loss_history = []
        test_loss_history = []
        
        # Reshape y if necessary to match (m, 1)
        if len(y_train.shape) == 1:
            y_train = y_train.reshape(-1, 1)
        if y_test is not None and len(y_test.shape) == 1:
            y_test = y_test.reshape(-1, 1)

        for epoch in range(epochs):
            # Forward
            y_pred_train = self.forward(X_train)
            
            # Loss
            loss_train = self.compute_loss(y_train, y_pred_train)
            train_loss_history.append(loss_train)
            
            if X_test is not None and y_test is not None:
                y_pred_test = self.forward(X_test)
                loss_test = self.compute_loss(y_test, y_pred_test)
                test_loss_history.append(loss_test)

            # Backward
            dw, db = self.backward(X_train, y_train, y_pred_train)
            
            # Update (Gradient Descent)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
        return train_loss_history, test_loss_history

    def predict(self, X):
        """Predict binary labels (0 or 1)."""
        probabilities = self.forward(X)
        return (probabilities >= 0.5).astype(int)
