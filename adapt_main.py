"""
CSCI 6201 Final Project - ADAPT Lite Fault Detection
Author: Cole VonOhlen 
Email: cole.vonohlen@gwu.edu
Date: December 11, 2026

Description: Main codeblock to perform overall analysis on NASA's Advanced Diagnostics and Prognostics Testbed (ADAPT) challenge set. 
  
"""

from load_data import load_set
import tree_v1
import forest_v1
import tree_v2
import forest_v2
import forest_v3
import transformer_v1
import transformer_v2
import transformer_v3
import visulize

#Main codeblock to send data to load_data, get it back and distribute to all the models, then hand it to visulize
def main():
    train_runs, train_labels = load_set(                                                                #Passing training data to function in load_data 
        "Training",                                                                                     #Name used in printout
        "Data/DXC09_Industrial_Tier1SampleData_20090225",                                               #File of training data
        "Data/DXC09_Industrial_Tier1SampleData_20090225/ADAPTtier1Data.xls")                            #Answer key file
    test_runs, test_labels = load_set(                                                                  #Passing testing data to function in load_data  
        "Test",                                                                                         #Name used in printout
        "Data/DXC09_Industrial_Tier1CompetitionData20090327",                                           #File of testing data
        "Data/DXC09_Industrial_Tier1CompetitionData20090327/ADAPTtier1CompetitionData.xls")             #Answer key file

    attempts = [tree_v1, forest_v1, tree_v2, forest_v2, forest_v3, transformer_v1, transformer_v2, transformer_v3]       #List of model attempts 

    results = []                                                                                        #Create an empty list for results
    for attempt in attempts:                                                                            #Loop to go through all the model outputs
        result = attempt.run_attempt(train_runs, train_labels, test_runs, test_labels)                  #Sends data to models run_attempt function and gets bundled data back
        results.append(result)                                                                          #Add model data to results list 

    print("Attempt    Accuracy")                                                                        #Prints heading for inital chart
    for result in results:                                                                              #Loops through all the results
        print(f"{result['name']:<10} {result['accuracy']: .1%} ")                                       #Prints out the the name and accuracy of each model attempt
 
    visulize.make_charts(results)                                                                       #Send all results to visulize to make charts


#Main block to run only when called
if __name__ == "__main__":                                                                                  
    main()                                                                                              #Calling codeblock and running program
    


   
