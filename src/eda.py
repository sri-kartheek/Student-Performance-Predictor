import pandas as pd

# Load dataset
df = pd.read_csv("data/StudentsPerformance.csv")

# First 5 rows
print("========== FIRST 5 ROWS ==========")
print(df.head())

# Shape
print("\n========== SHAPE ==========")
print(df.shape)

# Columns
print("\n========== COLUMNS ==========")
print(df.columns)

# Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Dataset information
print("\n========== INFO ==========")
df.info()

# Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())