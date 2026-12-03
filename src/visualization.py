import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Charger les données
df = pd.read_excel("data/raw/Shanghai_T2DM_Summary.xlsx")

# ==========================
# 1. Distribution Hypoglycemia
# ==========================
plt.figure(figsize=(8, 5))

df["Hypoglycemia (yes/no)"].value_counts().plot(
    kind="bar",
    color=["skyblue", "red"]
)

plt.title("Distribution of Hypoglycemia")
plt.xlabel("Hypoglycemia")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.savefig("figures/hypoglycemia_distribution.png")
plt.show()

# ==========================
# 2. Distribution BMI
# ==========================
plt.figure(figsize=(8, 5))

plt.hist(
    df["BMI (kg/m2)"],
    bins=10,
    color="orange",
    edgecolor="black"
)

plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.savefig("figures/bmi_distribution.png")
plt.show()

# ==========================
# 3. Distribution Gender
# ==========================
plt.figure(figsize=(8, 5))

df["Gender (Female=1, Male=2)"].value_counts().plot(
    kind="bar",
    color=["pink", "skyblue"]
)

plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.savefig("figures/gender_distribution.png")
plt.show()

# ==========================
# 4. Age vs Hypoglycemia
# ==========================
plt.figure(figsize=(8, 5))

sns.boxplot(
    x="Hypoglycemia (yes/no)",
    y="Age (years)",
    data=df
)

plt.title("Age vs Hypoglycemia")

plt.tight_layout()
plt.savefig("figures/age_vs_hypoglycemia.png")
plt.show()