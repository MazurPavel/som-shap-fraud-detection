# ===============================================
# Autoencoder Baseline for Fraud Detection (Vesta Dataset)
# ===============================================
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras

# ===============================================
# 1. Load and clean dataset
# ===============================================
df = pd.read_csv("vesta_sample_numeric.csv")
print("✅ Loaded dataset:", df.shape)

if 'isFraud' not in df.columns:
    raise ValueError("⚠️ 'isFraud' column not found in dataset!")

# Очистка от NaN и бесконечностей
df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(df.median())

# Отделяем признаки и метки
X = df.drop(columns=['isFraud'])
y = df['isFraud']

# Нормализация (в диапазон [0,1]) — обязательно для стабильности Autoencoder
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Проверим, всё ли чисто
if np.isnan(X_scaled).any():
    raise ValueError("❌ Still found NaN after cleaning!")

# Разделяем выборки
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# ===============================================
# 2. Build Autoencoder
# ===============================================
input_dim = X_train.shape[1]
encoding_dim = 14  # bottleneck layer size

autoencoder = keras.Sequential([
    keras.layers.Input(shape=(input_dim,)),  # ✅ заменено: безопаснее, чем input_shape в Dense
    keras.layers.Dense(encoding_dim * 2, activation="relu"),
    keras.layers.Dense(encoding_dim, activation="relu"),
    keras.layers.Dense(encoding_dim * 2, activation="relu"),
    keras.layers.Dense(input_dim, activation="sigmoid")
])

# добавляем clipnorm для предотвращения NaN
autoencoder.compile(optimizer=keras.optimizers.Adam(clipnorm=1.0), loss='mse')

# ===============================================
# 3. Train Autoencoder (only on non-fraud data)
# ===============================================
X_train_normal = X_train[y_train == 0]
start_time = time.time()

history = autoencoder.fit(
    X_train_normal, X_train_normal,
    epochs=30,               # 💡 50 можно вернуть позже, пока ставим 30 для стабильности
    batch_size=256,
    shuffle=True,
    validation_split=0.1,
    verbose=1
)

train_time = round(time.time() - start_time, 2)
print(f"⏱️ Training completed in {train_time} seconds")

# ===============================================
# 4–8. (оставь без изменений, как у тебя)
# ===============================================
# ===============================================
# 4. Evaluate the trained Autoencoder (post-training)
# ===============================================
print("\n🔍 Starting evaluation...")

try:
    reconstructions = autoencoder.predict(X_test)
    mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)

    # Find optimal threshold
    precision, recall, thresholds = precision_recall_curve(y_test, mse)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    optimal_threshold = thresholds[np.argmax(f1_scores)]
    y_pred = (mse > optimal_threshold).astype(int)

    # Metrics
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auprc = average_precision_score(y_test, mse)

    print("\n=== Autoencoder Evaluation Results ===")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"AUPRC: {auprc:.4f}")
    print(f"Optimal threshold: {optimal_threshold:.6f}")

    # === Plot PR Curve ===
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, color='purple', label=f"AUPRC={auprc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve (Autoencoder - Vesta Dataset)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("autoencoder_pr_curve.png", dpi=300)
    plt.show()
    print("✅ Saved autoencoder_pr_curve.png")

    # === Update Baseline Table ===
    new_row = pd.DataFrame({
        'Model': ['Autoencoder'],
        'Precision': [prec],
        'Recall': [rec],
        'F1-Score': [f1],
        'Runtime (s)': [train_time],
        'Explainability': ['Medium (Reconstruction Error)']
    })

    try:
        base_df = pd.read_csv("baseline_comparison.csv")
        updated = pd.concat([base_df, new_row], ignore_index=True)
    except FileNotFoundError:
        updated = new_row

    updated.to_csv("baseline_comparison_extended.csv", index=False)
    print("✅ Saved baseline_comparison_extended.csv")

    # === Bar Chart ===
    plt.figure(figsize=(7, 4))
    sns.barplot(data=updated, x='Model', y='F1-Score', palette='crest')
    plt.title("Figure 9.9 — Extended Baseline Comparison (Vesta Dataset)")
    plt.ylabel("F1-Score")
    plt.xlabel("Model")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig("baseline_comparison_extended.png", dpi=300)
    plt.show()
    print("✅ Saved Figure 9.9 (baseline_comparison_extended.png)")

except Exception as e:
    print("⚠️ Error during evaluation:", e)
