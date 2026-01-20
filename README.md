# Credit Card Fraud Detection – Sampling Techniques Comparison

**Course Assignment** – Understanding the impact of sampling methods on imbalanced classification

## 🎯 Objective

The goal of this project is to demonstrate how different **sampling techniques** affect the performance of machine learning models on a highly **imbalanced credit card fraud dataset**.

We compare **5 sampling methods** across **5 different classifiers** and visualize how each combination performs (measured by accuracy on the original test set).

## 📊 Dataset

- **Source**: [Creditcard_data.csv](Creditcard_data.csv)  
- **Rows**: ~800 (small version of the well-known Kaggle Credit Card Fraud dataset)  
- **Features**: Time, V1–V28 (PCA-transformed), Amount  
- **Target**: Class (0 = genuine, 1 = fraud)  
- **Imbalance ratio**: ~84:1 (very few fraud cases)

## 🛠️ Methodology

1. **Data Preparation**
   - Stratified train-test split (80:20)
   - Feature scaling using `StandardScaler` (important for Logistic Regression, SVM, KNN)

2. **Sampling Techniques** (applied **only on training data**)
   | Code Name     | Technique              | Type          | Library function                     |
   |---------------|------------------------|---------------|--------------------------------------|
   | Sampling1     | Random Over-sampling   | Oversampling  | `RandomOverSampler`                  |
   | Sampling2     | SMOTE                  | Oversampling  | `SMOTE`                              |
   | Sampling3     | ADASYN                 | Oversampling  | `ADASYN`                             |
   | Sampling4     | Random Under-sampling  | Undersampling | `RandomUnderSampler`                 |
   | Sampling5     | Borderline-SMOTE       | Oversampling  | `BorderlineSMOTE`                    |

3. **Models Used**
   | Code | Model                        | Key Parameters                              |
   |------|------------------------------|---------------------------------------------|
   | M1   | Logistic Regression          | `max_iter=1000`                             |
   | M2   | Decision Tree                | `max_depth=10`                              |
   | M3   | Random Forest                | `n_estimators=100`, `max_depth=12`          |
   | M4   | Support Vector Classifier    | `kernel='rbf'`, `probability=True`          |
   | M5   | K-Nearest Neighbors          | `n_neighbors=5`                             |

4. **Evaluation**
   - Trained each model on resampled training data
   - Measured **accuracy** on the **original (unbalanced) test set**
   - Goal: see how sampling affects generalization to realistic (imbalanced) data

## 📈 Results

### Accuracy Table (%)
| Model    | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|----------|-----------|-----------|-----------|-----------|-----------|
| **M1**   | 90.97     | **92.26** | 92.26     | 60.00     | 91.61     |
| **M2**   | **99.35** | 98.06     | 98.06     | 50.97     | 98.71     |
| **M3**   | **99.35** | 98.71     | 98.71     | 56.77     | 99.35     |
| **M4**   | 95.48     | **96.13** | 96.13     | 52.26     | 96.13     |
| **M5**   | **96.77** | 92.26     | 92.26     | 69.03     | 93.55     |

### Best Sampling Technique per Model

- **M1** (Logistic Regression): Sampling2 (SMOTE) → **92.26%**
- **M2** (Decision Tree): Sampling1 (RandomOverSampler) → **99.35%**
- **M3** (Random Forest): Sampling1 (RandomOverSampler) → **99.35%**
- **M4** (SVC): Sampling2 (SMOTE) → **96.13%**
- **M5** (KNN): Sampling1 (RandomOverSampler) → **96.77%**

**Observation**:  
Random oversampling (Sampling1) and SMOTE (Sampling2) consistently give the best or near-best results on this small dataset.  
Random undersampling (Sampling4) performs the worst — likely because it removes too much useful majority class information.

## 📊 Visualization – Accuracy Trends

![Accuracy Trends Across Sampling Techniques by Model](accuracy_trend_line.png)

**Key observations from the line plot:**
- Most models show a sharp **drop in performance** with **Sampling4** (random undersampling)
- Tree-based models (M2, M3) are very robust — maintain >98% even after most sampling methods
- Linear models (M1) and distance-based models (M5) suffer more when aggressive undersampling is applied
- Oversampling methods (1,2,3,5) generally preserve high performance

## 🗂️ Repository Contents
.

├── Creditcard_data.csv # Original dataset

├── creditcard_sampling_comparison.py # Main script

├── accuracy_trend_line.png # Trend line plot

├── accuracy_heatmap.png # Heatmap (optional – if generated)

└── README.md # This file

text

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
```

# 2. Run the script
python creditcard_sampling_comparison.py
The script will:

Print results table

Show best method per model

Generate and save the line plot (and heatmap if you kept it)

## 📝 Key Learnings
Random undersampling can be very harmful on small datasets (massive information loss)

SMOTE / RandomOverSampler are safer choices for fraud detection tasks

Tree-based models are generally more robust to sampling artifacts


Accuracy alone is limited — in real fraud detection we should also look at Precision, Recall, F1, PR-AUC
