Comparative Analysis of Supervised Learning Algorithms Under Data Corruption

Overview

This project evaluates the robustness of 5 supervised learning algorithms against three types of data corruption: missing values, Gaussian noise, and outliers. The analysis spans 5 diverse datasets with 10 runs per combination to ensure statistical significance.

Research Questions

Which algorithm is most robust to missing data?
Which algorithm handles noise best?
Which algorithm is most resistant to outliers?
What is the overall best algorithm for corrupted data?
Which datasets are most sensitive to each corruption type?

Algorithms Tested

Logistic Regression
Decision Tree
K-Nearest Neighbors (KNN)
Support Vector Machine (SVM)
Random Forest

Datasets Used
Dataset	
Iris	(samples=150,	features=4,	task=Multi-class classification)
Heart Disease	(samples=303,	features=13,	task=Binary classification)
Titanic	(samples=800,	features=6,	task=Binary classification)
Wine Quality	(samples=4,898, features=11,	task=Binary classification)
Credit Card Fraud	(samples=2000,	features=20,	task=Binary classification

Corruption Types

Corruption	
Missing Values	(10% MCAR with median imputation)
Gaussian Noise	(σ = 0.1 × feature standard deviation)
Outliers	      (5% contamination with 5× standard deviation)

Key Findings

Most Robust Overall: Random Forest
Most Harmful Corruption: Missing Data
Best for Missing Data: Random Forest / Logistic Regression
Best for Noise: Random Forest
Best for Outliers: Random Forest

Output Files

After running the analysis, the following files are generated:
	
Figure1_Baseline_Performance.png	(Baseline performance comparison)
Figure2_Degradation_Heatmaps.png	(Heatmaps of degradation by corruption)
Figure3_Algorithm_Ranking.png	(Algorithm rankings by corruption type)
Figure4_Dataset_Sensitivity.png	(Dataset sensitivity analysis)
results_baseline.csv	(Baseline performance metrics)
results_degradation.csv	(Complete degradation results with p-values)

Requirements

numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=0.24.0
scipy>=1.7.0

Installation

# Clone the repository
git clone https://github.com/yourusername/algorithm-robustness-analysis.git
cd algorithm-robustness-analysis

# Install dependencies
pip install -r requirements.txt

# Run the analysis
python analysis.py

# Run the complete analysis
python analysis.py

# Or run in Jupyter Notebook
jupyter notebook analysis.ipynb

Results Summary

Overall Algorithm Ranking:
1. Random Forest: -0.0086 average degradation
2. KNN: -0.0096
3. Logistic Regression: -0.0098
4. Decision Tree: -0.0099
5. SVM: -0.0114

Corruption Type Severity:
MISSING: -0.0179 average degradation
OUTLIERS: -0.0080
NOISE: -0.0036

Statistical Methodology

10 runs per algorithm-dataset-corruption combination
Paired t-test for statistical significance (p < 0.05)
Stratified train-test split (70-30)
Weighted recall as evaluation metric

Project Structure
text
├── analysis.py              # Main analysis script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── results_baseline.csv    # Baseline performance results
├── results_degradation.csv # Degradation results
└── figures/                # Generated visualizations
    ├── Figure1_Baseline_Performance.png
    ├── Figure2_Degradation_Heatmaps.png
    ├── Figure3_Algorithm_Ranking.png
    └── Figure4_Dataset_Sensitivity.png


Author
Pratiksha Kamble

