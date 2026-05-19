import pandas as pd

df1 = pd.read_csv("insider_threat_clean_dataset.csv")

print(len(df1))

df2 = pd.read_csv("insider_threat_clean_dataset_cleaned.csv")

print(len(df2))
