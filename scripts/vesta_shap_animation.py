import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingClassifier
from minisom import MiniSom
import shap
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import Counter
import os

# 📁 Загрузка данных
df = pd.read_csv("vesta_sample.csv")
df = df.select_dtypes(include=[np.number])
df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

X = df.drop(columns=["isFraud"])
y = df["isFraud"]

# ⚖️ Нормализация
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 🧠 SOM обучение
som = MiniSom(x=10, y=10, input_len=X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=42)
som.train_batch(X_scaled, num_iteration=100)

coords = np.array([som.winner(x) for x in X_scaled])
cluster_ids = [f"{x[0]}_{x[1]}" for x in coords]
top2 = [c for c, _ in Counter(cluster_ids).most_common(2)]
binary_mask = [c in top2 for c in cluster_ids]
X_bin = X_scaled[binary_mask]
cluster_bin = np.array([0 if c == top2[0] else 1 for c in np.array(cluster_ids)[binary_mask]])

# 🤖 Surrogate модель
clf = GradientBoostingClassifier(n_estimators=50, random_state=42)
clf.fit(X_bin, cluster_bin)

# 🔍 SHAP-анализ
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_bin[:100])
shap_df = pd.DataFrame(np.abs(shap_values), columns=X.columns)
top_features = shap_df.mean().sort_values(ascending=False).head(10)

# 🎥 Анимация
fig, ax = plt.subplots(figsize=(8, 5))
bar_container = ax.barh(top_features.index, np.zeros_like(top_features.values), color=plt.cm.plasma(np.linspace(0, 1, 10)))
ax.set_xlim(0, top_features.max() * 1.1)
ax.set_xlabel("Mean |SHAP Value|")
ax.set_title("SHAP Feature Importance Over Time")

def update(frame):
    partial_values = top_features.values * (frame / 20)
    for rect, h in zip(bar_container, partial_values):
        rect.set_width(h)
    return bar_container

ani = FuncAnimation(fig, update, frames=21, blit=False, repeat=False)
ani.save("shap_animation_vesta.gif", writer='pillow', fps=5)
print("✅ SHAP анимация сохранена как shap_animation_vesta.gif")
