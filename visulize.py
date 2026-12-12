"""
CSCI 6201 Final Project - ADAPT Lite Fault Detection
Author: Cole VonOhlen 
Email: cole.vonohlen@gwu.edu
Date: December 11, 2026

Description: Create graphs and figures of data from the models.  
  
"""

from pathlib import Path 
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path("Figures")                                #Folder to put graphics in

#Standardized colors and fonts
GOLD = "#AC9E6E"                                                    #Highlight color
BLACK = "#1A1A1A"                                                   #Text color
GRAY = "#4A4A4A"                                                    #Labels and reference lines
LIGHT_GRAY = "#C4C4C4"                                              #Other lines
plt.rcParams["font.family"] = ["Calibri", "Carlito", "DejaVu Sans"] #Standard fonts
plt.rcParams["font.size"] = 12                                      #Standard font size

BASELINE = 50.0                                                     #Study used around 50/50 split for healthy and faulty
NASA_BEST = 96.8                                                    #Best result presented by NASA 

#Removes the box around a chart, keeping on the axis we read values from
def clean_axes(ax, keep="bottom"):                                  
    for side in ["top", "right", "left", "bottom"]:                 #Goes through all 4 cahrt edges
        ax.spines[side].set_visible(side == keep)                   #Shows only edges you keep
    ax.spines[keep].set_color(LIGHT_GRAY)                           #Makes the edge light gray
    ax.tick_params(colors=GRAY, length=0)                           #Gray tick labels, no tick marks


#Horizontal bar chart for every attempt
def attempts_chart(results):
    names = []                                                      #Empty list for model names
    accuracies = []                                                 #Empty list for accuracies
    for result in results:                                          #Goes through each models bundle 
        names.append(result["name"])                                #Adds model name
        accuracies.append(result["accuracy"]*100)                   #Adds accuracy as a percent 

    best = accuracies.index(max(accuracies))                        #Position highest accuracy
    colors = []                                                     #Empty list for colors
    for i in range(len(results)):                                   #Goes through each bar
        if i == best:                                               #Best model
            colors.append(GOLD)                                     #Gets gold
        else:                                                       #All other models
            colors.append(LIGHT_GRAY)                               #Get light gray 

    fig, ax = plt.subplots(figsize=(8, 5))                          #Creates a 8x5 chart
    positions = list(range(len(results)))[::-1]                     #Bar positions, reversed so the first attempt is on top
    ax.barh(positions, accuracies, color=colors, height=0.65, zorder=2) #Draws bars in front of the lines
    ax.set_yticks(positions)                                        #One label per bar
    ax.set_yticklabels(names, color=BLACK)                          #Model names down the left side

    for i, result in enumerate(results): 
        label = f"{accuracies[i]:.1f}%   {result['correct']}/{result['total']}" #Gives percentage and results
        ax.text(accuracies[i] - 1.5, positions[i], label, va="center", ha="right", fontsize=11,
            color=BLACK, fontweight="bold" if i == best else "normal", zorder=3)                    #Writes inside the bar ends

    ax.axvline(BASELINE, color=GRAY, linestyle="--", linewidth=1.2, zorder=1)                       #Dashed baseline line
    ax.text(BASELINE, len(results) - 0.35, "Baseline: ~50% ", fontsize=9, color=GRAY, va="bottom")  #Baseline label
    ax.axvline(NASA_BEST, color=GOLD, linestyle=":", linewidth=1.8, zorder=1)                       #Dotted line for NASA
    ax.text(NASA_BEST, len(results) - 0.35, f"NASA ProADAPT {NASA_BEST}% ", fontsize=9, color=GRAY, 
        va="bottom", ha="right")                                                                    #NASA line label                                                              

    ax.set_xlim(0, 105)                                                         #Accuracy axis from 0 to just past 100
    ax.set_ylim(-0.6, len(results) + 0.6)                                       #Room above the top bar for the line labels
    ax.set_title("Model Comparison", color=BLACK, fontweight="bold", fontsize=15, pad=22)   #Chart Title
    ax.set_xlabel("Test Accuracy (%)", color=GRAY)                              #Bottom axis label
    ax.set_ylabel("Models", color=GRAY)                                         #Side axis label
    clean_axes(ax)                                                              #Removes box around chart
    fig.tight_layout()                                                          #Keeps labels from being cut
    fig.savefig(OUTPUT / "attempts_accuracy.png", dpi=200)                      #Saves chart
    plt.close(fig)                                                              #Cloeses to free memory

#Confusion Matrix for best attempt
def best_confusion_matrix(best):
    matrix = best["matrix"]                                                     #2x2 grid of counts from the bundle
    cell_names = [["Correct: Healthy", "False Alarm"],["Missed Fault", "Correct: Faulty"]] #Cell labels
    shades = LinearSegmentedColormap.from_list("gold", ["#F2F0EA", GOLD])       #Color scale from pale to gold

    fig, ax = plt.subplots(figsize=(5, 5))                                      #Creates a 5x5 chart
    ax.imshow(matrix, cmap=shades, vmin=0, vmax=matrix.max())                   #Colors each cell by its count
    for row in range(2):                                                        #Goes through each row
        for col in range(2):                                                    #Goes through each column
            ax.text(col, row - 0.08, str(matrix[row][col]), ha="center",
                va="center", fontsize=30, fontweight="bold", color=BLACK)       #Big count in each cell
            ax.text(col, row + 0.22, cell_names[row][col], ha="center", 
                va="center", fontsize=11, color=GRAY)                           #Cell name under count
    
    ax.set_xticks([0,1])                                                        #Two columns
    ax.set_xticklabels(["Healthy", "Faulty"], color=BLACK)                      #Column labels
    ax.set_yticks([0, 1])                                                       #Two rows
    ax.set_yticklabels(["Healthy", "Faulty"], color=BLACK)                      #Row labels
    ax.set_xlabel("Predicted", color=BLACK, fontweight="bold")                  #What the model said
    ax.set_ylabel("Actual", color=BLACK, fontweight="bold")                     #What really happened
    ax.xaxis.set_label_position("top")                                          
    ax.xaxis.tick_top()                                                         #Puts column labeles above the grid
    ax.set_title(best["name"], color=BLACK, fontweight="bold", fontsize=17, pad=46)   #Chart Title
    ax.annotate(f"{best['correct']} of {best['total']} Correct", xy=(0.5, 1),
            xycoords="axes fraction", xytext=(0,34), textcoords="offset points",
            ha="center", fontsize=11, color=GRAY )                                #Score under title
    for side in ["top", "right", "left", "bottom"]:                               #Goes through all 4 chart edges
        ax.spines[side].set_visible(False)                                        #Removes the box
    ax.tick_params(length=0)                                                      #No tick marks
    ax.axhline(0.5, color="white", linewidth=4)                                   #White gap between rows
    ax.axvline(0.5, color="white", linewidth=4)                                   #White gap between columns
    fig.tight_layout()                                                          #Keeps labels from being cut
    fig.savefig(OUTPUT / "best_confusion_matrix.png", dpi=200)                  #Saves chart
    plt.close(fig)                                                              #Cloeses to free memory


#Top 10 features for the best attempt (Only if model gave importance scores)
def best_importance(best):
    top = best["importance"].sort_values().tail(10)                             #10 largest scores, smallest first

    fig, ax = plt.subplots(figsize=(8, 5))                                      #Creates a 8x5 chart
    ax.barh(top.index, top.values, color=GOLD, height=0.65)                     #One gold bar per feature
    ax.set_xlabel("Importance (share of the model's decisions)", color=GRAY)    #Bottom axis label
    ax.set_title(f"Top 10 features: {best['name']}")                            #Chart title
    clean_axes(ax)                                                              #Removes box around chart
    fig.tight_layout()                                                          #Keeps labels from being cut
    fig.savefig(OUTPUT / "best_feature_importance.png", dpi=200)                #Saves chart
    plt.close(fig)                                                              #Cloeses to free memory
   

#Make figures from results list
def make_charts(results):
    attempts_chart(results)                                                 #Comparison of every model

    best = results[0]                                                       #Start by assuming the first is the best
    for result in results:                                                  #Go through each models bundle
        if result["accuracy"] > best["accuracy"]:                           #Higher accuracy found
            best = result                                                   #Set to best
    
    best_confusion_matrix(best)                                             #Best model confusion matrix

    for result in results:                                                  #Go through each models bundle
        if result["name"] == "forest_v2":                                   #Best transformer didn't have importance so hard-coded a forest model
            best_importance(result)                                         #A version of importance

    print(f"Saved figues to {OUTPUT} - Best Attempt: {best['name']}")
