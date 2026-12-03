# %% Import Libraries
import pandas as pd
from pathlib import Path
from enums.config import ConfigEnum



# %% Load Dataset
def load_dataset(folder_path: str, file_name: str, sheet_name: int | str = 0) -> pd.DataFrame:
    """
    Load a dataset from an Excel (.xlsx) file inside a given folder.
    """
    full_path = Path(folder_path) / file_name
    return pd.read_excel(full_path, sheet_name=sheet_name)




# %% Test Load
df = load_dataset(ConfigEnum.ORIGINAL_DATASET_PATH.value, ConfigEnum.ORIGINAL_DATASET_SHEET_NAME.value)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
df.head()




# %% Selecting Target Columns
target_cols = [
    "fld_ReadDateTime",
    "fld_InsActPowerTotal",
    "fld_InsCurTotal",
    "fld_InsTHDCurrentTotal"
]
available_cols = [col for col in target_cols if col in df.columns]
df_stress = df[available_cols].copy()
print("Selected Columns:", available_cols)
print("Number of Rows and Columns:", df_stress.shape)
df_stress.head(10)




# %% Number Of NaN Values
nan_counts = df_stress.isna().sum()
print("Number of NaN values in each column:\n",nan_counts)




# %% Drop NaN Values
df_stress_cleaned = df_stress.dropna()
print("Shape after dropping NaN values:", df_stress_cleaned.shape)
df_stress_cleaned.tail(10)




# %% Basic Statistics
metric_cols = ["fld_InsActPowerTotal", "fld_InsCurTotal", "fld_InsTHDCurrentTotal"]
stats = df_stress[metric_cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
print(stats[["count", "mean", "std", "min", "5%", "25%", "50%", "75%", "95%", "max"]])




# %% Chronological Check & Unmarked / Invalid Timestamp Detection
df_prep = df_stress_cleaned.copy()
df_prep["fld_ReadDateTime"] = pd.to_datetime(df_prep["fld_ReadDateTime"], errors='coerce')
invalid_dt_mask = df_prep["fld_ReadDateTime"].isna()
if invalid_dt_mask.any():
    print("Invalid or unmarked timestamps found:")
    print(df_prep[invalid_dt_mask].head(10))
is_sorted_before = df_prep.loc[~invalid_dt_mask, "fld_ReadDateTime"].is_monotonic_increasing
print(f"Was it arranged chronologically at the beginning?: {is_sorted_before}")
df_prep = df_prep.sort_values("fld_ReadDateTime", na_position="last").reset_index(drop=True)
df_prep["time_diff"] = df_prep["fld_ReadDateTime"].diff()
print("\nThe most frequent time differences (top 10):")
print(df_prep["time_diff"].value_counts(dropna=False).head(10))
dup_dt_mask = df_prep["fld_ReadDateTime"].notna() & df_prep["fld_ReadDateTime"].duplicated(keep=False)
print(f"\nNumber of rows with duplicate timestamps: {dup_dt_mask.sum()}")
expected_delta = pd.Timedelta(minutes=1)
irregular_gap_mask = df_prep["time_diff"].notna() & (df_prep["time_diff"] != expected_delta)
print(f"Number of rows with irregular time gaps (a minute): {irregular_gap_mask.sum()}")




# %% Update Table with Tolerance Flag & Label Operating States (Time Series is not chronological and irregular time gaps exist)
df_clean = df_prep[df_prep["fld_ReadDateTime"].notna()].copy()
df_clean = df_clean.sort_values("fld_ReadDateTime").reset_index(drop=True)
df_clean["time_diff"] = df_clean["fld_ReadDateTime"].diff()
is_normal_step = df_clean["time_diff"].isna() | df_clean["time_diff"].between(pd.Timedelta(seconds=45), pd.Timedelta(seconds=75))
df_clean["timing_status"] = ConfigEnum.NORMAL_1M.value
df_clean.loc[~is_normal_step, "timing_status"] = ConfigEnum.IRREGULAR.value
print("\nTiming Status Counts:")
print(df_clean["timing_status"].value_counts())
def classify_state_by_current(current):
    if pd.isna(current):
        return ConfigEnum.UNKNOWN.value
    elif current <= ConfigEnum.STOP_MAX_CURRENT.value:
        return ConfigEnum.NOT_WORKING.value
    elif current <= ConfigEnum.STANDBY_MAX_CURRENT.value:
        return ConfigEnum.IDLE.value
    else:
        return ConfigEnum.WORKING.value
df_clean["operating_state"] = df_clean["fld_InsCurTotal"].apply(classify_state_by_current)
print("\nOperating State Counts:")
state_counts = df_clean["operating_state"].value_counts(dropna=False)
state_pct = (df_clean["operating_state"].value_counts(normalize=True, dropna=False) * 100).round(2)
print(pd.DataFrame({"Count": state_counts, "Percentage": state_pct}))
print("\nSample of the final cleaned DataFrame:")
print(df_clean.groupby("operating_state")[metric_cols].agg(["count", "min", "median", "max"]))




# %% Save Cleaned Dataset
output_dir = Path(ConfigEnum.FINAL_DATASET_PATH.value)
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / ConfigEnum.FINAL_DATASET_SHEET_NAME.value
df_final = df_clean.drop(columns=["time_diff", "timing_status"])
df_final.to_excel(output_path, index=False)
print(f"\nCleaned dataset saved to: {output_path}")

