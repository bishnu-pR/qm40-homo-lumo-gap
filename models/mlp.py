import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    """
    Feed-forward neural network for regression.

    Args:
        input_dim  : number of input features
        hidden_dims: list of hidden layer widths, e.g. [256, 128, 64]
        dropout    : dropout probability applied after each hidden layer
    """

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.2):
        super().__init__()
        layers = []
        in_dim = input_dim
        for out_dim in hidden_dims:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def train_model(
        self,
        X_train,
        y_train,
        epochs: int = 100,
        batch_size: int = 512,
        lr: float = 1e-3,
        device: str = "cpu",
    ) -> list[float]:
        """
        Train on (X_train, y_train) and return per-epoch train loss.

        X_train, y_train: numpy arrays or torch tensors
        """
        self.to(device)
        X = torch.tensor(X_train, dtype=torch.float32)
        y = torch.tensor(y_train, dtype=torch.float32)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True,
                            num_workers=0, persistent_workers=False)

        optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        history = []

        for epoch in range(1, epochs + 1):
            self.train()
            epoch_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimiser.zero_grad()
                loss = criterion(self(xb), yb)
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item() * len(xb)
            epoch_loss /= len(X)
            history.append(epoch_loss)
            if epoch % 2 == 0:
                print(f"Epoch {epoch:>4}/{epochs}  train_loss={epoch_loss:.4f}")

        return history

    def predict(self, X, device: str = "cpu") -> torch.Tensor:
        self.eval()
        self.to(device)
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32).to(device)
            return self(X_t).cpu()
