"""
CSCI 6201 Final Project - ADAPT Lite Fault Detection
Author: Cole VonOhlen 
Email: cole.vonohlen@gwu.edu
Date: November 23, 2026

Description: Code to pull in and process data from NASA's Advanced Diagnostics and Prognostics Testbed (ADAPT) challenge set. 
  
"""

from pathlib import Path 
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

OUTPUT = Path("Figures")

#
def attempts_chart(results):
    names = []
    accuracies = []
    labels = []
    for result in results:
        names.append(result["name"])
        accuracies.append(result["accuracy"]*100)
        labels.append(f"{result['correct']}/{result['total']}")

    best = accuracies.index(max(accuracies))
    worst = accuracies.index(min(accuracies))
    colors = []
    for i in range(len(results)):
        if i == best:
            colors.append("tab:green")
        elif i == worst:
            colors.append("tab:red")
        else:
            colors.append("tab:gray")


    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, accuracies, color=colors)
    ax.bar_label(bars, labels=labels)

    ax.axhline(50, color="black", linestyle="--")
    ax.text(-0.4, 51.5, "Baseline: ~50% ", fontsize=9, bbox=dict(facecolor="white", edgecolor="none"))
    ax.axhline(96.8, color="gold", linestyle=":")
    ax.text(-0.4, 98.5, "NASA ProDiagnose DXC 2009 - Expert Model 96.8% (Full dataset - Not directly comparable)",
    fontsize=9, bbox=dict(facecolor="white", edgecolor="none"))

    ax.set(ylabel="Test accuracy (%)", ylim=(0, 105), title="Test accuracy by attempt (62 competition runs)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "attempts_accuracy.png", dpi=150)
    plt.close(fig)

#Confusion Matrix 
def best_confusion_matrix(best):
    fig, ax = plt.subplots(figsize=(5, 5))
    display = ConfusionMatrixDisplay(confusion_matrix=best["matrix"], display_labels= ["Healthy", "Faulty"])
    display.plot(ax=ax, colorbar=False, cmap="magma")
    ax.set(title=f"{best['name']} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT / "best_confusion_matrix.png", dpi=150)
    plt.close(fig)

#Top 10 features for the best attempt (Only if model gave importance scores)
def best_importance(best):
    top = best["importance"].sort_values().tail(10)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.values)
    ax.set(xlabel="importance (share of the model's decisions)", title=f"Top 10 features: {best['name']}")
    fig.tight_layout()
    fig.savefig(OUTPUT / "best_feature_importance.png", dpi=150)
    plt.close(fig)

#Make figures from results list
def make_charts(results):
    attempts_chart(results)

    best = results[0]
    for result in results:
        if result["accuracy"] > best["accuracy"]:
            best = result
    
    best_confusion_matrix(best)
    if "importance" in best:
        best_importance
    print(f"Saved figues to {OUTPUT} - Best Attempt: {best['name']}")
