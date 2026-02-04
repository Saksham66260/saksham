import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.combine import SMOTETomek
import warnings
warnings.filterwarnings('ignore')

# Step 1: Load the dataset


url = "https://raw.githubusercontent.com/AnjulaMehto/Sampling_Assignment/main/Creditcard_data.csv"
df = pd.read_csv(url)

print(f"\nDataset Shape: {df.shape}")
print(f"\nClass Distribution (Before Balancing):")
print(df['Class'].value_counts())
print(f"Imbalance Ratio: {df['Class'].value_counts()[0]/df['Class'].value_counts()[1]:.2f}:1")

# Step 2: Balancing the dataset using SMOTE
X = df.drop('Class', axis=1)
y = df['Class']

# Applying SMOTE to balance the dataset
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

print(f"\nClass Distribution (After Balancing with SMOTE):")
print(pd.Series(y_balanced).value_counts())

# Creating balanced dataframe
df_balanced = pd.DataFrame(X_balanced, columns=X.columns)
df_balanced['Class'] = y_balanced

# Step 3 & 4: Defining 5 Different Sampling Techniques
def simple_random_sampling(df, sample_size):
    """Sampling1: Simple Random Sampling"""
    return df.sample(n=sample_size, random_state=42)

def systematic_sampling(df, sample_size):
    """Sampling2: Systematic Sampling"""
    interval = len(df) // sample_size
    indices = np.arange(0, len(df), interval)[:sample_size]
    return df.iloc[indices]

def stratified_sampling(df, sample_size):
    """Sampling3: Stratified Sampling"""
    return df.groupby('Class', group_keys=False).apply(
        lambda x: x.sample(n=sample_size//2, random_state=42)
    )

def cluster_sampling(df, sample_size):
    """Sampling4: Cluster Sampling (using random clusters)"""
    n_clusters = 10
    df_copy = df.copy()
    df_copy['cluster'] = np.random.randint(0, n_clusters, len(df))
    selected_clusters = np.random.choice(n_clusters, size=n_clusters//2, replace=False)
    clustered_data = df_copy[df_copy['cluster'].isin(selected_clusters)]
    return clustered_data.drop('cluster', axis=1).sample(n=min(sample_size, len(clustered_data)), random_state=42)

def bootstrap_sampling(df, sample_size):
    """Sampling5: Bootstrap Sampling"""
    return df.sample(n=sample_size, replace=True, random_state=42)

# Calculating sample size using Cochran's formula
# n = (Z^2 * p * q) / E^2
# Z = 1.96 (95% confidence), p = 0.5, q = 0.5, E = 0.05
z = 1.96
p = 0.5
margin_error = 0.05
sample_size = int((z**2 * p * (1-p)) / (margin_error**2))
print(f"\nCalculated Sample Size (Cochran's formula): {sample_size}")

# Step 5: Defining ML Models
models = {
    'M1: Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'M2: Decision Tree': DecisionTreeClassifier(random_state=42),
    'M3: Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'M4: SVM': SVC(kernel='linear', random_state=42),
    'M5: KNN': KNeighborsClassifier(n_neighbors=5)
}

sampling_techniques = {
    'Sampling1 (Simple Random)': simple_random_sampling,
    'Sampling2 (Systematic)': systematic_sampling,
    'Sampling3 (Stratified)': stratified_sampling,
    'Sampling4 (Cluster)': cluster_sampling,
    'Sampling5 (Bootstrap)': bootstrap_sampling
}

# Creating results dataframe
results = pd.DataFrame(index=models.keys(), columns=sampling_techniques.keys())



# Training and evaluating models with different sampling techniques
for sampling_name, sampling_func in sampling_techniques.items():
    
    
    # Creating sample
    sample_df = sampling_func(df_balanced, sample_size)
    
    # Spliting features and target
    X_sample = sample_df.drop('Class', axis=1)
    y_sample = sample_df['Class']
    
    # Spliting into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X_sample, y_sample, test_size=0.2, random_state=42, stratify=y_sample
    )
    
    for model_name, model in models.items():
        # Training model
        model.fit(X_train, y_train)
        
        # Predicting
        y_pred = model.predict(X_test)
        
        # Calculating accuracy
        accuracy = accuracy_score(y_test, y_pred) * 100
        results.loc[model_name, sampling_name] = round(accuracy, 2)
        
        

# Converting to numeric
results = results.astype(float)




# DETAILED ANALYSIS: BEST SAMPLING FOR EACH MODEL


best_sampling_per_model = {}
for model in results.index:
    best_sampling = results.loc[model].idxmax()
    best_accuracy = results.loc[model].max()
    worst_sampling = results.loc[model].idxmin()
    worst_accuracy = results.loc[model].min()
    improvement = best_accuracy - worst_accuracy
    
    best_sampling_per_model[model] = {
        'best_sampling': best_sampling,
        'best_accuracy': best_accuracy,
        'worst_sampling': worst_sampling,
        'worst_accuracy': worst_accuracy,
        'improvement': improvement
    }
    
  

# Finding best model for each sampling technique


best_model_per_sampling = {}
for sampling in results.columns:
    best_model = results[sampling].idxmax()
    best_accuracy = results[sampling].max()
    worst_model = results[sampling].idxmin()
    worst_accuracy = results[sampling].min()
    
    best_model_per_sampling[sampling] = {
        'best_model': best_model,
        'best_accuracy': best_accuracy
    }
    
    

# Overall best combination
best_combination = results.stack().idxmax()
best_accuracy_overall = results.stack().max()


# Summary table for best sampling per model

summary_df = pd.DataFrame({
    'Model': list(best_sampling_per_model.keys()),
    'Best Sampling Technique': [v['best_sampling'] for v in best_sampling_per_model.values()],
    'Best Accuracy (%)': [v['best_accuracy'] for v in best_sampling_per_model.values()],
    'Worst Accuracy (%)': [v['worst_accuracy'] for v in best_sampling_per_model.values()],
    'Improvement (%)': [v['improvement'] for v in best_sampling_per_model.values()]
})


# Count best sampling techniques
sampling_wins = summary_df['Best Sampling Technique'].value_counts()



# Save results to CSV
results.to_csv('sampling_results.csv')



# SAVE DETAILED REPORT
with open('detailed_report.txt', 'w') as f:
   
    f.write("CREDIT CARD FRAUD DETECTION - SAMPLING ASSIGNMENT\n")
    f.write("DETAILED ANALYSIS REPORT\n")
   
    
    f.write("RESULTS TABLE\n")
    f.write(results.to_string() + "\n\n")
    
    
    f.write("ANSWER: WHICH SAMPLING GIVES BEST ACCURACY ON WHICH MODEL\n")
   
    
    for model in results.index:
        best_sampling = results.loc[model].idxmax()
        best_accuracy = results.loc[model].max()
        f.write(f"{model}\n")
        f.write(f" Best Sampling: {best_sampling}\n")
        f.write(f"   Best Accuracy: {best_accuracy:.2f}%\n\n")
    
    
    f.write("BEST MODEL FOR EACH SAMPLING TECHNIQUE\n")
    
    
    for sampling in results.columns:
        best_model = results[sampling].idxmax()
        best_accuracy = results[sampling].max()
        f.write(f"{sampling}\n")
        f.write(f"   Best Model: {best_model}\n")
        f.write(f" Best Accuracy: {best_accuracy:.2f}%\n\n")
    
   
    f.write("OVERALL BEST COMBINATION\n")
    
    f.write(f"Model: {best_combination[0]}\n")
    f.write(f"Sampling Technique: {best_combination[1]}\n")
    f.write(f"Accuracy: {best_accuracy_overall:.2f}%\n\n")
    
    
    f.write("SUMMARY TABLE\n")
    f.write(summary_df.to_string(index=False) + "\n\n")
    
    
    f.write("STATISTICAL INSIGHTS\n")
    f.write(f"Average accuracy: {results.values.mean():.2f}%\n")
    f.write(f"Standard deviation: {results.values.std():.2f}%\n")
    f.write(f"Highest accuracy: {results.values.max():.2f}%\n")
    f.write(f"Lowest accuracy: {results.values.min():.2f}%\n")
    f.write(f"Range: {results.values.max() - results.values.min():.2f}%\n\n")
    
    f.write("Sampling Technique Performance (Times being best):\n")
    for sampling, count in sampling_wins.items():
        f.write(f"  {sampling}: {count} model(s)\n")




