import pandas as pd

df = pd.read_excel("data/raw/Shanghai_T2DM_Summary.xlsx")

print(
    df["Hypoglycemia (yes/no)"]
    .value_counts()
)