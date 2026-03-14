import pandas as pd

# Path to the file on the Desktop (after renaming)
file_path = "/Users/dabert/Desktop/paysim_dataset.csv"

# Load the large dataset
df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)
print("Column names:", df.columns.tolist())
print("Fraud class distribution (isFraud):\n", df['isFraud'].value_counts())

# Sample 100,000 rows for lightweight processing
df_sample = df.sample(n=100000, random_state=42)

# Save the sample as a new CSV
df_sample.to_csv("paysim_sample.csv", index=False)

print("✅ Sample file 'paysim_sample.csv' has been saved successfully!")