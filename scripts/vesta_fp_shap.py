# ===============================================
#  STEP 13: Deep Learning Baseline — Autoencoder
# ===============================================
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, precision_recall_curve
import numpy as np
import time

print("\n=== Deep Learning Baseline: Autoencoder ===")

# --- 1. Load dataset ---
df = pd.read_csv("vesta_sample_numeric.csv")
y = df["isFraud"].values
X = df.drop(columns=["isFraud"]).astype(np.float32)

# --- 2. Split into train/test ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- 3. Define Autoencoder architecture ---
input_dim = X_train.shape[1]
encoding_dim = 14

autoencoder = keras.Sequential([
    keras.layers.Dense(encoding_dim * 2, activation="relu", input_shape=(input_dim,)),
    keras.layers.Dense(encoding_dim, activation="relu"),
    keras.layers.Dense(encoding_dim * 2, activation="relu"),
    keras.layers.Dense(input_dim, activation="sigmoid")
])

autoencoder.compile(optimizer="adam", loss="mse")

# --- 4. Train only on non-fraud (normal) samples ---
X_train_norm = X_train[y_train == 0]

print("Training Autoencoder on normal transactions...")
start_time = time.time()
history = autoencoder.fit(
    X_train_norm, X_train_norm,
    epochs=50,
    batch_size=256,
    shuffle=True,
    validation_split=0.1,
    verbose=0
)
train_time = round(time.time() - start_time, 2)
print(f"✅ Training complete in {train_time} seconds.")

# --- 5. Reconstruction error ---
reconstructions = autoencoder.predict(X_test)
mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)

# --- 6. Find optimal threshold ---
precision, recall, thresholds = precision_recall_curve(y_test, mse)
f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
optimal_threshold = thresholds[np.argmax(f1_scores)]

# --- 7. Classify anomalies ---
y_pred = (mse > optimal_threshold).astype(int)

# --- 8. Compute metrics ---
ae_prec = precision_score(y_test, y_pred)
ae_rec = recall_score(y_test, y_pred)
ae_f1 = f1_score(y_test, y_pred)
ae_auprc = average_precision_score(y_test, mse)

print("\n=== Autoencoder Results (Vesta Dataset) ===")
print(f"Precision: {ae_prec:.4f}")
print(f"Recall: {ae_rec:.4f}")
print(f"F1-Score: {ae_f1:.4f}")
print(f"AUPRC: {ae_auprc:.4f}")
print(f"Optimal threshold: {optimal_threshold:.6f}")

# --- 9. Append to baseline comparison ---
try:
    baseline_results.loc[len(baseline_results)] = [
        "Autoencoder (Deep Learning)",
        ae_prec, ae_rec, ae_f1, train_time, "Moderate (reconstruction error)"
    ]
except:
    baseline_results = pd.DataFrame({
        "Model": ["Autoencoder (Deep Learning)"],
        "Precision": [ae_prec],
        "Recall": [ae_rec],
        "F1-Score": [ae_f1],
        "Runtime (s)": [train_time],
        "Explainability": ["Moderate (reconstruction error)"]
    })

# --- 10. Save updated comparison ---
baseline_results.to_csv("baseline_comparison_extended.csv", index=False)
print("✅ Saved extended baseline results to baseline_comparison_extended.csv")

# --- 11. Plot updated chart ---
plt.figure(figsize=(7,4))
sns.barplot(data=baseline_results, x="Model", y="F1-Score", palette="crest")
plt.title("Figure 9.9 — Extended Baseline Comparison (Vesta Dataset)")
plt.ylabel("F1-Score")
plt.xlabel("Model")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("baseline_comparison_extended.png", dpi=300)
plt.show()
print("✅ Saved Figure 9.9 (baseline_comparison_extended.png)")
