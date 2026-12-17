import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. Load Dataset
df = pd.read_csv('data/erp_customer_transactions.csv')
X = df.drop(columns=['customer_id', 'churn'])
y = df['churn']

# 2. Train-Test Split (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Define ML Pipelines
models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(random_state=42))
    ]),
    'Random Forest': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42))
    ])
}

# 4. Training, Cross-Validation & Evaluation
for name, pipeline in models.items():
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='roc_auc')
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    print(f"=== {name} ===")
    print(f"5-Fold CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"Test ROC-AUC:      {roc_auc_score(y_test, y_prob):.4f}")
    print(classification_report(y_test, y_pred))

# 5. Feature Importance Visualization (Random Forest)
rf_model = models['Random Forest'].named_steps['clf']
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values()

plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='#2b5c8f')
plt.title('Feature Importance for B2B Customer Churn Prediction')
plt.xlabel('Relative Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300)
print("Saved visualization: feature_importance.png")
