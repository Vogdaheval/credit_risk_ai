import pandas as pd

print("Starting program...")

df = pd.read_csv("data/german_credit_data.csv")

print("Dataset loaded!")

print(df.head())