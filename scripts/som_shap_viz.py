import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingClassifier
from minisom import MiniSom
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("/Users/dabert/Desktop/creditcard.csv", nrows=10000)
X = df.drop(columns=["Class"])
y = df["Class"]

# Normalize
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Train SOM
som = MiniSom(x=10, y=10, input_len=X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=42)
som.train_batch(X_scaled, num_iteration=100)

# Get cluster coordinates
coords = np.array([som.winner(x) for x in X_scaled])
cluster_ids = [f"{x[0]}_{x[1]}" for x in coords]

# Choose 2 most common clusters
from collections import Counter
top2 = [c for c, _ in Counter(cluster_ids).most_common(2)]

# Create binary labels: 0 if top2[0], 1 if top2[1], else skip
binary_mask = [c in top2 for c in cluster_ids]
X_binary = X_scaled[binary_mask]
cluster_binary = np.array([0 if c == top2[0] else 1 for c in np.array(cluster_ids)[binary_mask]])

# Train surrogate model
clf = GradientBoostingClassifier(n_estimators=50, random_state=42)
clf.fit(X_binary, cluster_binary)

# SHAP analysis
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_binary[:100])  # limit to 100 for speed

# Convert to DataFrame
shap_df = pd.DataFrame(np.abs(shap_values), columns=X.columns)

# Mean SHAP values
top_features = shap_df.mean().sort_values(ascending=False).head(10)

# Plot
plt.figure(figsize=(8, 5))
sns.barplot(x=top_features.values, y=top_features.index, palette="magma")
plt.title("Top SHAP Features (Binary SOM Clusters)")
plt.xlabel("Mean |SHAP Value|")
plt.tight_layout()
plt.savefig("/Users/dabert/Desktop/cluster_shap_visual.png", dpi=300)
plt.show()

print("✅ cluster_shap_visual.png saved to Desktop!")
