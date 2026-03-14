import pandas as pd

# Путь к train_transaction.csv
file_path = "/Users/dabert/Desktop/train_transaction.csv"

# Читаем только первые 150 000 строк (можно изменить на 100_000 или 200_000)
df = pd.read_csv(file_path, nrows=150000)

# Информация о структуре
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Fraud distribution (isFraud):\n", df['isFraud'].value_counts())

# Сохраняем сэмпл
df.to_csv("vesta_sample.csv", index=False)
print("✅ Sample saved as vesta_sample.csv")