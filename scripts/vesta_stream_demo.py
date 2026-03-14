# ===============================================
# vesta_stream_demo.py
# Simulated Fraud Detection Stream (Demo Script)
# ===============================================

import pandas as pd
import shap
import matplotlib.pyplot as plt
import time
import random
import joblib

# === 1. Load the trained surrogate model ===
print("🔹 Loading pre-trained surrogate model...")
model = joblib.load("vesta_surrogate_model.pkl")

# === 2. Load numeric dataset ===
print("🔹 Loading dataset (vesta_sample_numeric.csv)...")
df = pd.read_csv("vesta_sample_numeric.csv")

# === 3. Prepare feature columns ===
train_features = [col for col in df.columns if col not in ['TransactionID', 'isFraud']]
X = df[train_features]
print(f"✅ Using {len(train_features)} features for inference (must match training features).")

# === 3.1. Check and auto-fix feature mismatch ===
print("\n🧠 Checking feature alignment with trained model...")
model_features = model.get_booster().feature_names
missing = set(model_features) - set(X.columns)
extra = set(X.columns) - set(model_features)
print(f"Model trained on {len(model_features)} features.")
print(f"Dataset has {len(X.columns)} features.")
print(f"Missing columns: {missing}")
print(f"Extra columns: {extra}")

# If missing features exist — add them as zero-filled columns
if missing:
    for col in missing:
        X[col] = 0
    X = X[model_features]  # reorder columns to match model
    print(f"✅ Added {len(missing)} missing columns with default values (0).")
else:
    print("✅ Feature alignment OK.")

# === 4. Create SHAP explainer ===
print("🔹 Initializing SHAP explainer...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# === 5. Simulated streaming loop ===
print("\n🔄 Simulated Fraud Detection Stream started...\n")

for i in range(5):  # показать 5 случайных транзакций
    idx = random.randint(0, len(X) - 1)
    sample = X.iloc[idx:idx + 1]
    pred = model.predict(sample)[0]

    print(f"Transaction {idx} — Predicted cluster: {pred}")
    print("Generating SHAP explanation...")

    shap.force_plot(
        explainer.expected_value,
        shap_values[idx, :],
        sample,
        matplotlib=True,
        show=False
    )
    plt.title(f"Transaction {idx} — Prediction: {'Suspicious' if pred == 1 else 'Normal'}")
    plt.savefig(f"stream_txn_{i}.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ Saved SHAP force plot as stream_txn_{i}.png\n")
    time.sleep(2)

print("🏁 Stream simulation complete. Check saved PNG files.")
