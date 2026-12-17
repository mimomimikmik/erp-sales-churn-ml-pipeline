import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 2000

data = pd.DataFrame({
    'customer_id': [f'CUST-{1000+i}' for i in range(n_samples)],
    'tenure_months': np.random.randint(1, 60, n_samples),
    'total_invoices': np.random.randint(1, 120, n_samples),
    'avg_order_value_usd': np.round(np.random.uniform(150, 5000, n_samples), 2),
    'days_since_last_order': np.random.randint(1, 180, n_samples),
    'support_tickets_count': np.random.poisson(2.5, n_samples),
    'payment_delay_days': np.random.randint(0, 45, n_samples),
    'erp_modules_subscribed': np.random.randint(1, 6, n_samples)
})

# Logika realistis untuk menentukan probabilitas churn (berhenti berlangganan/beli)
churn_score = (
    0.03 * data['days_since_last_order'] +
    0.25 * data['support_tickets_count'] +
    0.05 * data['payment_delay_days'] -
    0.04 * data['tenure_months'] -
    0.30 * data['erp_modules_subscribed'] +
    np.random.normal(0, 1.5, n_samples)
)

data['churn'] = (churn_score > 1.8).astype(int)
data.to_csv('data/erp_customer_transactions.csv', index=False)
print("Dataset successfully generated: data/erp_customer_transactions.csv")
