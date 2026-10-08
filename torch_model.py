import copy

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


class _RecurrentNet(nn.Module):
    def __init__(self, n_features, cell, hidden_size, num_layers, dropout):
        super().__init__()
        recurrent = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.recurrent = recurrent(
            n_features, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x):
        output, _ = self.recurrent(x)
        return self.head(output[:, -1]).squeeze(-1)


class TorchSequenceRegressor:
    """GRU/LSTM over a context window of feature rows, with validation early stopping.

    Inputs are the flattened (context_window * n_features) rows built by the
    predictor; they are reshaped and standardised here.
    """

    def __init__(
        self,
        context_window,
        cell="gru",
        hidden_size=32,
        num_layers=1,
        dropout=0.2,
        max_epochs=60,
        patience=6,
        learning_rate=1e-3,
        batch_size=64,
        weight_decay=1e-4,
    ):
        self.context_window = context_window
        self.cell = cell
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.best_epoch = 0
        self.epochs_run = 0

    def _sequences(self, X):
        return torch.as_tensor(
            ((X.reshape(len(X), self.context_window, -1) - self._x_mean) / self._x_std),
            dtype=torch.float32,
        )

    def fit(self, X, y, X_val=None, y_val=None, epochs=None):
        """Train with early stopping when a validation set is given.

        Without validation data the model trains for exactly ``epochs`` epochs
        (used to refit on all data for the epoch count found by early stopping).
        """
        if X_val is None and epochs is None:
            raise ValueError("Provide validation data for early stopping or a fixed epoch count.")
        n_features = X.shape[1] // self.context_window
        cube = X.reshape(len(X), self.context_window, n_features)
        self._x_mean = cube.mean(axis=(0, 1), keepdims=True)
        self._x_std = cube.std(axis=(0, 1), keepdims=True)
        self._x_std[self._x_std == 0] = 1.0
        self._y_mean = float(np.mean(y))
        self._y_std = float(np.std(y)) or 1.0

        train_x = self._sequences(X)
        train_y = torch.as_tensor((y - self._y_mean) / self._y_std, dtype=torch.float32)
        if X_val is not None:
            val_x = self._sequences(X_val)
            val_y = torch.as_tensor((y_val - self._y_mean) / self._y_std, dtype=torch.float32)

        self.net = _RecurrentNet(
            n_features, self.cell, self.hidden_size, self.num_layers, self.dropout
        )
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_function = nn.MSELoss()
        total_epochs = epochs if X_val is None else self.max_epochs

        best_loss = np.inf
        best_state = None
        epochs_without_improvement = 0
        self.val_loss_history = []
        self.train_loss_history = []
        for epoch in range(1, total_epochs + 1):
            self.net.train()
            order = torch.randperm(len(train_x))
            batch_losses = []
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = loss_function(self.net(train_x[batch]), train_y[batch])
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
            self.train_loss_history.append(float(np.mean(batch_losses)))
            self.epochs_run = epoch

            if X_val is None:
                self.best_epoch = epoch
                continue
            self.net.eval()
            with torch.no_grad():
                val_loss = float(loss_function(self.net(val_x), val_y))
            self.val_loss_history.append(val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.net.state_dict())
                self.best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            scaled = self.net(self._sequences(X)).numpy()
        return scaled * self._y_std + self._y_mean
