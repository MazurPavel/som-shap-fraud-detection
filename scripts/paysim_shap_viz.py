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

# ✅ Print current working directory (for debug)
print("📂 Current directory:", os.getcwd())
print("📄 Files in project folder:", os.listdir())

# ✅ Load PaySim
df = pd.read_csv("paysim_sample.csv", nrows=10000)

print("✅ PaySim dataset loaded:", df.shape)

# 🧹 Filter numeric only + drop NA
df = df.select_dtypes(include=[np.number]).dropna()

X = df.drop(columns=["isFraud"])
y = df["isFraud"]

# 🔃 Normalize
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 🧠 SOM
som = MiniSom(x=10, y=10, input_len=X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=42)
som.train_batch(X_scaled, num_iteration=100)

# 🧲 Cluster coords
coords = np.array([som.winner(x) for x in X_scaled])
cluster_ids = [f"{x[0]}_{x[1]}" for x in coords]

# 🎯 Most common clusters
top2 = [c for c, _ in Counter(cluster_ids).most_common(2)]
mask = [c in top2 for c in cluster_ids]
X_binary = X_scaled[mask]
cluster_binary = np.array([0 if c == top2[0] else 1 for c in np.array(cluster_ids)[mask]])

# 🤖 Train surrogate model
clf = GradientBoostingClassifier(n_estimators=50, random_state=42)
clf.fit(X_binary, cluster_binary)

# 💡 SHAP
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_binary[:100])
shap_df = pd.DataFrame(np.abs(shap_values), columns=X.columns)
top_features = shap_df.mean().sort_values(ascending=False).head(10)

# 📷 Save path
save_path = "/Users/dabert/Desktop/paysim_cluster_shap.png"

# 📊 Plot
plt.figure(figsize=(8, 5))
sns.barplot(x=top_features.values, y=top_features.index, palette="inferno")
plt.title("Top SHAP Features (PaySim SOM)")
plt.xlabel("Mean |SHAP Value|")
plt.tight_layout()
plt.savefig(save_path, dpi=300)
print("✅ Image saved to:", save_path)
plt.show()
