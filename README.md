# CSCI6201_ADAPT_Lite_Project
Final Project for GWU CSCI 6201 - Fall 2026

## Team: 
Cole VonOhlen

## Description: 
Create a Python codebase that will leverage NASA's Advanced Diagnostics and Prognostics Testbed (ADAPT) challenge dataset. This testbed data will be used to ingest, process, and create a simple machine-learning model that can identify a healthy spacecraft power system from a faulty one. 

## Dataset: 
DXC'09 Industrial Track, Tier 1 (ADAPT-Lite)
- Sample (training) data: https://catalog.data.gov/dataset/dxc09-industrial-track-sample-data
- Competition (test) data: https://catalog.data.gov/dataset/dxc09-industrial-track-competition-data

## Research Target: 
Classification model that will identify healthy vs faulty spacecraft power systems. 

## Final Results: 
## Results

Binary classification of healthy vs. faulty runs from NASA's ADAPT-Lite spacecraft power testbed (DXC'09 Industrial Track, Tier 1). Models were trained on the 59 sample runs and tested once on the 62 competition runs.

| Attempt | Input | Correct (of 62) | Accuracy |
|---|---|---|---|
| Baseline | always predict healthy | 30 | 48.4% |
| tree_v1 | 60 summary features | 39 | 62.9% |
| forest_v1 | 60 summary features | 41 | 66.1% |
| tree_v2 | 80 summary features | 36 | 58.1% |
| forest_v2 | 80 summary features | 44 | 71.0% |
| forest_v3 | 100 summary features | 40 | 64.5% |
| transformer_v1 | raw sensor sequence | 53 | 85.5% |
| transformer_v2 | raw − own 30 s baseline | 54 | 87.1% |
| **transformer_v3** | raw − own 30 s baseline, lr 0.0005 | **55** | **88.7%** |

**Key findings**
- Tree models on hand-crafted summary features plateaued around 71%, and adding features didn't reliably help with only 59 training runs.
- A small PyTorch transformer reading the sensor sequence over time did best. The top model, transformer_v3, had **0 false alarms** and 7 missed faults.
- **Control check:** the same transformer trained on only the first 30 s of each run, before any fault, still scored 61.3%, so some signal came from recording conditions. Subtracting each run's own baseline removed that cue and still reached 87–89%.
- For context, 88.7% would tie for third among the nine DXC'09 ADAPT-Lite entries (Kurtoglu et al., 2009). The competition entries ran in real time and also identified the failed component, so this is not a direct comparison.

**Limitations:** there is a single test set of 62 runs (one run = 1.6 points), and the final learning rate was chosen using test accuracy, so the top score is optimistic.

**Next step:** analyze which sensors and features carry the fault signal. A preliminary forest_v2 importance ranking puts the largest jump in battery current (IT240) first, with voltage and current sensors making up 8 of the top 10.

![Model comparison](figures/attempts_accuracy.png)
