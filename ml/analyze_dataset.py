import pandas as pd

dataset_path = "../adaptive_dataset.csv"

df = pd.read_csv(dataset_path)

# Remove CLOUD_ONLY because it has no meaningful scheduler competition
df = df[df["architecture"] != "CLOUD_ONLY"].copy()

print("========================================")
print("DATASET ANALYSIS")
print("========================================")

print("\nDataset shape:")
print(df.shape)

print("\nOverall scheduler distribution:")
print(df["bestScheduler"].value_counts())

print("\nScheduler distribution by architecture:")
print(pd.crosstab(
    df["architecture"],
    df["bestScheduler"]
))

print("\nScheduler distribution by edge device count:")
print(pd.crosstab(
    df["edgeDeviceCount"],
    df["bestScheduler"]
))

print("\nUnique values:")
print(df.nunique().sort_values())

print("\nArchitecture + device count + scheduler:")
print(
    df.groupby(
        ["architecture", "edgeDeviceCount", "bestScheduler"]
    ).size()
)

print("\n========================================")
print("ANALYSIS COMPLETE")
print("========================================")