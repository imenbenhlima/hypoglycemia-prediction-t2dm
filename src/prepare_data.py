import pandas as pd

# Chargement
df = pd.read_excel("data/raw/Shanghai_T2DM_Summary.xlsx")

# Target
df["Hypoglycemia (yes/no)"] = df["Hypoglycemia (yes/no)"].map({
    "no": 0,
    "yes": 1
})

# Supprimer identifiant patient
df = df.drop("Patient Number", axis=1)

# Afficher les types
print(df.dtypes)

print("\nShape:")
print(df.shape)