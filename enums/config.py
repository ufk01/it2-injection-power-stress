from enum import Enum, unique

@unique
class ConfigEnum(Enum):
    """
    Enum class for configuration options.
    """
    ORIGINAL_DATASET_PATH = r"original_dataset_path"
    ORIGINAL_DATASET_SHEET_NAME = "Injection1_Table.xlsx"
    FINAL_DATASET_PATH = r"final_dataset_path"
    FINAL_DATASET_SHEET_NAME = "Injection1_Table_Final.xlsx"
