import sys
import pandas as pd

# Fix encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load dataset
df = pd.read_csv("dataset_cache.csv")

print("Original columns:", df.columns.tolist())
print("\nFirst row before strip:")
print(df.iloc[0])

# Clean column names
df.columns = df.columns.str.strip()

print("\n\nColumns after strip:", df.columns.tolist())
print("\nFirst row after strip:")
print(df.iloc[0])

# Test accessing columns
print("\n\nTesting column access:")
row = df.iloc[0]
print("talimat:", row.get("talimat", "NOT FOUND"))
print("giriş:", row.get("giriş", "NOT FOUND"))
print("çıktı:", row.get("çıktı", "NOT FOUND"))
