import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Загружаем финальную таблицу
df = pd.read_csv("baseline_comparison_extended.csv", encoding="utf-16")


# 2. Строим финальную диаграмму
plt.figure(figsize=(7, 4))
sns.barplot(data=df, x="Model", y="F1-Score", palette="crest")
plt.title("Figure 9.9 — Extended Baseline Comparison (Vesta Dataset)")
plt.ylabel("F1-Score")
plt.xlabel("Model")
plt.xticks(rotation=25)
plt.tight_layout()

# 3. Сохраняем в файл
plt.savefig("baseline_comparison_extended_final.png", dpi=300)
plt.show()

print("✅ Saved updated Figure 9.9 (baseline_comparison_extended_final.png)")
