"""
CSCI 6201 Final Project - ADAPT Lite Fault Detection
Author: Cole VonOhlen 
Email: cole.vonohlen@gwu.edu
Date: December 11, 2026

Description: Third random forest model using mean change, spread change, slope, largest jump from the baseline and jump relative to normal noise. 
  
"""

import numpy as np 
import pandas as pd 
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier


#Take a full run table and condense it into one line of 100 features (4 per sensor)
def run_features(run):
    start = run[run["TIME"] <= 30]                                  #No faults were in the inital 30 seconds
    window = run[run["TIME"] > 30]                                  #Test window went form 30 to the end of the test

    row = {}                                                        #Creates an empty dictionary to hold the values
    for sensor in run.columns:                                      #Iterates through each sensor
        if sensor != "TIME":                                        #Visits all 20 sensor columns but skips TIME
            row[sensor + "_mean_change"] = window[sensor].mean() - start[sensor].mean() #Windows average minus start average
            row[sensor + "_spread_change"] = window[sensor].std() - start[sensor].std() #How much the readings shift after the start versus before
            row[sensor + "_slope"] = np.polyfit(window["TIME"], window[sensor], 1)[0]   #Fits a line through the windows readings
            row[sensor + "_max_jump"] = (window[sensor] - start[sensor].mean()).abs().max()  #Biggest dinstnace any reading shifts from the first 30 seconds
            row[sensor + "_jump_ratio"] = (window[sensor] - start[sensor].mean()).abs().max() / (start[sensor].std() + 0.001) #Largest jump measured in multiples of normal noise
    return row


#Turns a list of runs into a feature table with one run per row
def build_table(runs):
    rows = []                                                       #Creates an empty list to make one row per run
    for run in runs:                                                #Goes through every run in the answer key 
        rows.append(run_features(run))                              #Summarizes the run into one row of features and adds it
    return pd.DataFrame(rows)


#Pulls in data from main to train, test and produce results
def run_attempt(train_runs, train_labels, test_runs, test_labels):
    X_train = build_table(train_runs)                                   #Builds a table of 59 training runs
    X_test = build_table(test_runs)                                     #Builds a table of 62 test runs
    y_train = train_labels["faulty"].to_numpy()                         #Training answers, 1 for faulty and 0 for healthy
    y_test = test_labels["faulty"].to_numpy()                           #Test answers to use for scoring

    model = RandomForestClassifier(random_state=42)                     #Setting the model to random forest
    model.fit(X_train, y_train)                                         #Training the model on training run and answers 
    predictions = model.predict(X_test)                                 #Testing the model


    return {
        "name": "forest_v3",
        "accuracy": accuracy_score(y_test, predictions),
        "correct": int(np.sum(predictions == y_test)),
        "total": len(y_test),
        "matrix": confusion_matrix(y_test, predictions),
        "importance": pd.Series(model.feature_importances_, index=X_train.columns),
    }
 


