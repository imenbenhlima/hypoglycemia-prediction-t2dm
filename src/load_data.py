import pandas as pd

# Lire le fichier résumé
summary_path = "data/raw/Shanghai_T2DM_Summary.xlsx"

df = pd.read_excel(summary_path)

print("Shape :", df.shape)
print("\nColonnes :")
print(df.columns.tolist())

print("\nPremières lignes :")
print(df.head())