import pandas as pd

# 1. Загружаем первые 100,000 строк из Vesta (train_transaction.csv)
df = pd.read_csv('train_transaction.csv', nrows=100_000)

# 2. Оставляем только числовые признаки
df_numeric = df.select_dtypes(include=['number'])

# 3. Сохраняем готовую выборку
df_numeric.to_csv('vesta_sample_numeric.csv', index=False)

print("Готово. Файл сохранён как vesta_sample_numeric.csv")