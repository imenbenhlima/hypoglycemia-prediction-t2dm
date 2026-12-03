import pandas as pd

df = pd.read_excel("data/raw/Shanghai_T2DM_Summary.xlsx")

print("\nRépartition du sexe:")
print(df["Gender (Female=1, Male=2)"].value_counts())

print("\nHypoglycemia:")
print(df["Hypoglycemia (yes/no)"].value_counts())

print("\nAge moyen:")
print(df["Age (years)"].mean())

print("\nBMI moyen:")
print(df["BMI (kg/m2)"].mean())