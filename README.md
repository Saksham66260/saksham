# Sampling Assignment - Credit Card Fraud Detection

##  Overview
This project demonstrates the importance of sampling techniques in handling imbalanced datasets. It analyzes how different sampling strategies affect the performance of various machine learning models on a credit card fraud detection dataset.



## Dataset
**Source:** [Credit Card Dataset](https://github.com/AnjulaMehto/Sampling_Assignment/blob/main/Creditcard_data.csv)

The dataset is highly imbalanced with fraudulent transactions being a minority class, which is typical in real-world fraud detection scenarios.

##  Methodology

### 1. Dataset Balancing
- Used **SMOTE (Synthetic Minority Over-sampling Technique)** to balance the class distribution
- Ensures equal representation of both classes for fair model training

### 2. Sample Size Calculation
Used **Cochran's Formula** to determine optimal sample size:
```
n = (Z² × p × q) / E²
```
Where:
- Z = 1.96 (95% confidence level)
- p = 0.5 (maximum variability)
- q = 0.5 (1 - p)
- E = 0.05 (margin of error)
- **Calculated Sample Size: 384**

### 3. Sampling Techniques

| Sampling ID | Technique | Description |
|------------|-----------|-------------|
| **Sampling1** | Simple Random Sampling | Random selection of samples with equal probability |
| **Sampling2** | Systematic Sampling | Selection at regular intervals from ordered dataset |
| **Sampling3** | Stratified Sampling | Proportional sampling from each class stratum |
| **Sampling4** | Cluster Sampling | Random selection of entire clusters, then sampling |
| **Sampling5** | Bootstrap Sampling | Random sampling with replacement |

### 4. Machine Learning Models

| Model ID | Algorithm | Description |
|----------|-----------|-------------|
| **M1** | Logistic Regression | Linear probabilistic classifier |
| **M2** | Decision Tree | Tree-based classifier with splitting criteria |
| **M3** | Random Forest | Ensemble of decision trees |
| **M4** | SVM (Support Vector Machine) | Linear kernel-based classifier |
| **M5** | K-Nearest Neighbors | Distance-based classifier (k=5) |


##  How to Run

### Prerequisites
```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

### Execution
```bash
python sampling_assignment.py
```

### Output
- Console output with detailed results
- `sampling_results.csv` - Results matrix
- `detailed_report.txt`
  
## 📁 Repository Structure
```
├── sampling_assignment.py    # Main code file
├── sampling_results.csv       # Results output
├── detailed_report.txt        # Detailed report output
└── README.md                  # This file
            
```

## Author
Saksham Singh 102303157


