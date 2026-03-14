import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingClassifier
from minisom import MiniSom
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os

# 📂 Проверим текущую папку
print("📂 Current folder:", os.getcwd())
print("📄 Files:", os.listdir())

# ✅ Загрузим Vesta sample
df = pd.read_csv("vesta_sample.csv")
print("🔎 До чистки:", df.shape)

# 🧹 Оставим только числовые колонки
df = df.select_dtypes(include=[np.number])

# 🛠️ Заменим NaN и Inf на нули
df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(0)

print("✅ После замены NaN и Inf:", df.shape)

# 🔧 Признаки и целевая переменная
X = df.drop(columns=["isFraud"])
y = df["isFraud"]

# ⚖️ Нормализация
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 🧠 SOM
som = MiniSom(x=10, y=10, input_len=X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=42)
som.train_batch(X_scaled, num_iteration=100)

# 📷 U-Matrix Visualization (и сохранение)
plt.figure(figsize=(8, 6))
from pylab import bone, pcolor, colorbar
bone()
pcolor(som.distance_map().T, cmap='Blues')
colorbar()
plt.title("U-Matrix of SOM (Vesta Dataset)")

# 💾 Сохраним U-Matrix на рабочий стол
output_umatrix = os.path.expanduser("~/Desktop/vesta_som_umatrix.png")
plt.savefig(output_umatrix, dpi=300)
plt.show()

# 🧭 Координаты кластеров
coords = np.array([som.winner(x) for x in X_scaled])
cluster_ids = [f"{x[0]}_{x[1]}" for x in coords]

# 🔍 Топ-2 самых частых кластера
top2 = [c for c, _ in Counter(cluster_ids).most_common(2)]

# 🎯 Бинарные метки
binary_mask = [c in top2 for c in cluster_ids]
X_bin = X_scaled[binary_mask]
cluster_bin = np.array([0 if c == top2[0] else 1 for c in np.array(cluster_ids)[binary_mask]])

# 🧹 Очистим от NaN / inf
X_bin = np.nan_to_num(X_bin, nan=0.0, posinf=0.0, neginf=0.0)

# 🤖 Обучим surrogate модель
clf = GradientBoostingClassifier(n_estimators=50, random_state=42)
clf.fit(X_bin, cluster_bin)

# 💡 SHAP-анализ
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_bin[:100])  # Только 100 записей

# 📊 В DataFrame
shap_df = pd.DataFrame(np.abs(shap_values), columns=X.columns)

# 📈 Топ-10 признаков
top_features = shap_df.mean().sort_values(ascending=False).head(10)

# 🎨 Визуализация SHAP
plt.figure(figsize=(8, 5))
sns.barplot(x=top_features.values, y=top_features.index, palette="plasma")
plt.title("Top SHAP Features (Binary SOM Clusters – Vesta)")
plt.xlabel("Mean |SHAP Value|")
plt.tight_layout()

# 💾 Сохраним SHAP-график на Desktop
output_shap = os.path.expanduser("~/Desktop/vesta_cluster_shap.png")
plt.savefig(output_shap, dpi=300)
plt.show()

print("✅ SHAP plot and U-Matrix saved to Desktop!")
