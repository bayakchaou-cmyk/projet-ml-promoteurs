import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score
from genomic_benchmarks.dataset_getters.pytorch_datasets import HumanNontataPromoters

torch.manual_seed(42)
np.random.seed(42)
os.makedirs("figures", exist_ok=True)

train = HumanNontataPromoters(split="train", version=0)
test = HumanNontataPromoters(split="test", version=0)

seq_train = [train[i][0] for i in range(len(train))]
y_train = np.array([train[i][1] for i in range(len(train))], dtype=np.float32)
seq_test = [test[i][0] for i in range(len(test))]
y_test = np.array([test[i][1] for i in range(len(test))], dtype=np.float32)

MAP = {"A": 0, "C": 1, "G": 2, "T": 3}
L = max(len(s) for s in seq_train + seq_test)

def one_hot(seqs):
    X = np.zeros((len(seqs), 4, L), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            k = MAP.get(c)
            if k is not None:
                X[i, k, j] = 1.0
    return X

Xtr = torch.from_numpy(one_hot(seq_train))
Xte = torch.from_numpy(one_hot(seq_test))
ytr = torch.from_numpy(y_train)

loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=128, shuffle=True)

model = nn.Sequential(
    nn.Conv1d(4, 64, kernel_size=8), nn.ReLU(), nn.MaxPool1d(2),
    nn.Conv1d(64, 128, kernel_size=8), nn.ReLU(),
    nn.AdaptiveMaxPool1d(1), nn.Flatten(),
    nn.Dropout(0.3), nn.Linear(128, 1),
)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

losses, aucs = [], []
for epoch in range(1, 31):
    model.train()
    total = 0.0
    for xb, yb in loader:
        opt.zero_grad()
        loss = loss_fn(model(xb).squeeze(1), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():
        proba = torch.sigmoid(model(Xte).squeeze(1)).numpy()
    acc = accuracy_score(y_test, proba > 0.5)
    auc = roc_auc_score(y_test, proba)
    losses.append(total / len(Xtr))
    aucs.append(auc)
    print(f"Epoch {epoch:2d}  loss={losses[-1]:.4f}  test acc={acc:.3f}  test AUC={auc:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(losses); ax[0].set_title("Training loss"); ax[0].set_xlabel("Epoch")
ax[1].plot(aucs); ax[1].set_title("Test AUC"); ax[1].set_xlabel("Epoch")
fig.tight_layout()
fig.savefig("figures/cnn_training.png", dpi=200)
print("Saved figures/cnn_training.png")