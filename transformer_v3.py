"""
CSCI 6201 Final Project - ADAPT Lite Fault Detection
Author: Cole VonOhlen 
Email: cole.vonohlen@gwu.edu
Date: December 11, 2026

Description: Second transformer model using 47 steps over the 20 sensors, taking out the baseline and lowering the learning rate.  
  
"""

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, confusion_matrix


STEPS = 47          #Shrink each run to 47 steps (average of every 10 readings)
EPOCHS = 100        #How many times the model sees the training runs


#Turn a list of runs into one 3D array, runs x time steps x 20 sensors
def build_sequences(runs):
    sequences = []                                                  #Initialize sequences
    for run in runs:                                                #Loop through runs
        readings = run.drop(columns=["TIME"]).to_numpy()[:470]      #Takes the readings and makes them the same length
        readings = readings - readings[:60].mean(axis=0)            #Removing baseline
        shrunk = readings.reshape(STEPS, 10, 20).mean(axis=1)       #Shrinks down the 470 readings to 47 time steps, averaging every 10
        sequences.append(shrunk)                                    #Add to the list
    return np.array(sequences)

#The model takes sensors in, uses attention across time and give healthy faulty answer
class RunTransformer(nn.Module):
    def __init__(self):                                                 #Set up the model layers
        super().__init__()                                              #Runs PyTorch's own setup
        self.embed = nn.Linear(20, 32)                                  #Turns each steps 20 sensor values into 32 numbers
        self.position = nn.Parameter(torch.zeros(1, STEPS, 32))         #Learns where each step sits in time
        layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, batch_first=True)   #One attention layer, 32 numbers per step, 4 heads
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)       #Stacks 2 attention layer and compares with each other
        self.classify = nn.Linear(32, 2)                                #Final layer, outputs healthy and faulty

    def forward(self, x):                                               #How data flows through the model
        x = self.embed(x) + self.position                               #Turn sensors into 32 numbers, add time position
        x = self.encoder(x)                                             #Attention, each step looks at every other step
        return self.classify(x.mean(dim=1))                             #Average across time, then score healthy vs faulty


#Recieves data from main, trains and test transformer, returns results
def run_attempt(train_runs, train_labels, test_runs, test_labels):
    torch.manual_seed(42)                                                   #Fixes randomness so results repeat
    torch.set_num_threads(1)                                                #Uses one CPU core on Mac

    X_train = build_sequences(train_runs)                                   #Training runs as 47 x 20 sequence 
    X_test =  build_sequences(test_runs)                                    #Test runs as 47 x 20 sequence

    mean = X_train.mean(axis=(0, 1))                                        #Average each sensor across all training runs so volts and RPM are on the same scale
    std = X_train.std(axis=(0, 1)) + 0.001                                  #Spread of each sensor
    X_train = torch.tensor((X_train - mean) / std, dtype=torch.float32)     #Scale training data, convert to PyTorch format
    X_test = torch.tensor((X_test - mean) / std, dtype=torch.float32)       #Scale test data with the same training numbers
    y_train = torch.tensor(train_labels["faulty"].to_numpy())               #Training answers
    y_test = test_labels["faulty"].to_numpy()                               #Test answers, only used for scoring 

    model = RunTransformer()                                                #Create transformer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)             #Adjusts weights, turned down learning rate
    loss_function = nn.CrossEntropyLoss()                                   #Measures how wrong the pridictions are

    model.train()                                                           #Puts model in training mode
    for epoch in range(EPOCHS):                                             #Repeas training EPOCHS times 
        optimizer.zero_grad()                                               #Clears the last rounds adjustments 
        loss = loss_function(model(X_train), y_train)                       #How wrong the model is on trianing runs
        loss.backward()                                                     #Works out how to adjust each weight
        optimizer.step()                                                    #Adjust the weights a little
        if epoch % 10 == 0:                                                 #Every 10th round 
            print(f"Transformer epoch {epoch}: Loss {loss.item():.3f}")     #Track progress, loss shoudl drop 

    model.eval()                                                            #Switching to testing mode
    with torch.no_grad():                                                   #No learning during testing
        predictions = model(X_test).argmax(dim=1).numpy()                   #Picks healthy or faulty for each test run 

    return {
        "name": "transformer_v3",
        "accuracy": accuracy_score(y_test, predictions),
        "correct": int(np.sum(predictions == y_test)),
        "total": len(y_test),
        "matrix": confusion_matrix(y_test, predictions),
    }
