"""
CSCI 6201 Final Project - ADAPT Lite Fault Detection
Author: Cole VonOhlen 
Email: cole.vonohlen@gwu.edu
Date: December 11, 2026

Description: Code to pull in and process data from NASA's Advanced Diagnostics and Prognostics Testbed (ADAPT) challenge set. 
  
"""
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, confusion_matrix

STEPS = 47          # shrink each run to 47 steps (average of every 10 readings)
EPOCHS = 100        # how many times the model sees the training runs


# Turn a list of runs into one 3-D array: runs x time steps x 20 sensors
def build_sequences(runs):
    sequences = []
    for run in runs:
        readings = run.drop(columns=["TIME"]).to_numpy()[:470]     # first 470 readings x 20 sensors
        readings = readings - readings[:60].mean(axis=0)
        shrunk = readings.reshape(STEPS, 10, 20).mean(axis=1)      # 47 x 20
        sequences.append(shrunk)
    return np.array(sequences)


# The model: sensors in, attention across time, one healthy/faulty answer out
class RunTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(20, 32)                                  # 20 sensors -> 32 numbers per step
        self.position = nn.Parameter(torch.zeros(1, STEPS, 32))         # learns where each step is in time
        layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)       # attention: steps look at each other
        self.classify = nn.Linear(32, 2)                                # 2 outputs: healthy, faulty

    def forward(self, x):
        x = self.embed(x) + self.position
        x = self.encoder(x)
        return self.classify(x.mean(dim=1))                             # average over time, then decide


# Train on the training runs, test on the test runs, and return the standard bundle
def run_attempt(train_runs, train_labels, test_runs, test_labels):
    torch.manual_seed(42)
    torch.set_num_threads(1)

    X_train = build_sequences(train_runs)
    X_test = build_sequences(test_runs)

    # Scale each sensor using the training runs only, so volts and RPM are on the same scale
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1)) + 0.001
    X_train = torch.tensor((X_train - mean) / std, dtype=torch.float32)
    X_test = torch.tensor((X_test - mean) / std, dtype=torch.float32)
    y_train = torch.tensor(train_labels["faulty"].to_numpy())
    y_test = test_labels["faulty"].to_numpy()

    model = RunTransformer()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    loss_function = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_function(model(X_train), y_train)   # how wrong the model is on the training runs
        loss.backward()                                  # work out how to adjust each weight
        optimizer.step()                                 # adjust them a little
        if epoch % 10 == 0:
            print(f"Transformer epoch {epoch}: loss {loss.item():.3f}")

    model.eval()
    with torch.no_grad():
        predictions = model(X_test).argmax(dim=1).numpy()

    return {
        "name": "transformer_v3",
        "accuracy": accuracy_score(y_test, predictions),
        "correct": int(np.sum(predictions == y_test)),
        "total": len(y_test),
        "matrix": confusion_matrix(y_test, predictions),
    }