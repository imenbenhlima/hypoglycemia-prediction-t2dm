import pandas as pd

df = pd.read_excel("data/raw/Shanghai_T2DM_Summary.xlsx")

print("\nDimensions:")
print(df.shape)

print("\nValeurs manquantes:")
print(df.isnull().sum())

print("\nTypes:")
print(df.dtypes)