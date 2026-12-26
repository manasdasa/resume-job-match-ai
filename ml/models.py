"""Three classifiers that all read the same MiniLM job embeddings."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42


class MajorityClassifier:
    """Always predict the most common training label."""

    def __init__(self):
        self.majority_label = None

    def fit(self, X, y):
        labels, counts = np.unique(y, return_counts=True)
        self.majority_label = labels[int(np.argmax(counts))]
        return self

    def predict(self, X):
        if self.majority_label is None:
            raise RuntimeError("MajorityClassifier has not been trained")
        return np.array([self.majority_label] * len(X))


def train_logistic_regression(X, y, seed=SEED):
    model = LogisticRegression(
        max_iter=1000,
        random_state=seed,
    )
    model.fit(X, y)
    return model


class TinyNet(nn.Module):
    """Small network: 384 embedding numbers -> 64 hidden -> class scores."""

    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.layers(x)


class TorchClassifier:
    def __init__(self, class_names, seed=SEED, epochs=20, batch_size=64, lr=0.001):
        self.class_names = list(class_names)
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.model = None
        self.label_to_index = {name: i for i, name in enumerate(self.class_names)}

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        y_idx = np.array([self.label_to_index[label] for label in y], dtype=np.int64)
        features = torch.tensor(np.asarray(X), dtype=torch.float32)
        targets = torch.tensor(y_idx, dtype=torch.int64)
        loader = DataLoader(
            TensorDataset(features, targets),
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.model = TinyNet(features.shape[1], len(self.class_names))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        self.model.train()
        for _epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = loss_fn(self.model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("TorchClassifier has not been trained")
        self.model.eval()
        features = torch.tensor(np.asarray(X), dtype=torch.float32)
        with torch.no_grad():
            indexes = self.model(features).argmax(dim=1).cpu().numpy()
        return np.array([self.class_names[i] for i in indexes])
