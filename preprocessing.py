# %% Import Libraries
import pandas as pd
from enums.config import ConfigEnum

# %% Load Dataset
def load_dataset(file_path: str, sheet_name: int | str = 0) -> pd.DataFrame:
    """
    Load a dataset from an Excel (.xlsx) file.
    Args:
        file_path (str): Path to the Excel file.
        sheet_name (int | str): Sheet index or sheet name to read. Default is 0.
    Returns:
        pd.DataFrame: The loaded dataset.
    """
    return pd.read_excel(file_path, sheet_name=sheet_name)

# %% Test Load
df = load_dataset(ConfigEnum.ORIGINAL_DATASET_PATH.value, ConfigEnum.ORIGINAL_DATASET_SHEET_NAME.value)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
df.head()