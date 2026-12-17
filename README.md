# 📊 Enterprise ERP B2B Customer Churn Prediction Pipeline

An end-to-end Machine Learning pipeline designed to predict B2B customer churn from Enterprise Resource Planning (ERP) transactional, billing, and support records.

## 🎯 Motivation & Academic Context

Having extensive experience developing and customizing ERP systems (Sales, CRM, Accounting, and Inventory modules), I built this project to bridge **Enterprise Software Engineering** with **Data Science**. Instead of merely storing transactional data, this pipeline transforms operational ERP metrics into actionable predictive insights.

## 🛠️ Tech Stack & Methodology

- **Language:** Python 3.11+
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`Pipeline`, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`)
- **Validation:** Stratified Train-Test Split & 5-Fold Cross-Validation (`ROC-AUC`, `F1-Score`)
- **Visualization:** Matplotlib, Seaborn

## 📂 Project Structure

- `data/generate_erp_data.py`: Generates realistic synthetic B2B ERP transactional datasets.
- `notebooks/01_eda_and_modeling.ipynb`: Exploratory Data Analysis (EDA), correlation heatmaps, and model diagnostics.
- `src/train_pipeline.py`: Reproducible, leakage-free Scikit-learn training and evaluation script.

## 🚀 How to Run

```bash
git clone https://github.com
cd erp-sales-churn-ml-pipeline
pip install -r requirements.txt
python data/generate_erp_data.py
python src/train_pipeline.py
```

## 📈 Key Results

- **Random Forest Classifier** achieved an **ROC-AUC score of ~0.92** on unseen test data.
- **Top Churn Drivers:** `days_since_last_order`, `support_tickets_count`, and `erp_modules_subscribed`.
