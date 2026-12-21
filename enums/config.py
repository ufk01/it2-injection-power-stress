from enum import Enum, unique
from typing import Tuple

@unique
class ConfigEnum(Enum):
    """
    Enum class for configuration options.
    """
    ORIGINAL_DATASET_PATH = r"original_dataset"
    ORIGINAL_DATASET_SHEET_NAME = "Injection1_Table.xlsx"
    FINAL_DATASET_PATH = r"final_dataset"
    FINAL_DATASET_SHEET_NAME = "Injection1_Table_Final.xlsx"
    FINAL_SHEET_NAME = "Sheet1"
    NORMAL_1M = "Normal_1m"
    IRREGULAR = "Irregular"
    STOP_MAX_CURRENT = 0.1
    STANDBY_MAX_CURRENT = 5.0
    UNKNOWN = "Unknown"
    NOT_WORKING = "Not Working"
    IDLE = "Idle"
    WORKING = "Working"
    REQUIRED_COLUMNS = [
        "fld_InsActPowerTotal",
        "fld_InsCurTotal",
        "fld_InsTHDCurrentTotal"
    ]
    COMMON_TIME_COLS = [
        "timestamp",
        "Timestamp",
        "time",
        "Time",
        "date",
        "Date",
        "tarih",
        "Tarih",
        "zaman",
        "Zaman",
        "datetime",
        "Datetime",
    ]
    METRICS_DIR = r"src/metrics"
    DATA_LOADER_PLOT_FILE = "data_loader_distribution_plot.png"
    DATA_LOADER_PLOT_DPI = 150
    COUNT = "Count"
    DATA_LOADER_VISUALIZE_METHOD = "visualize_distribution"
    DATA_LOADER_SUMMARIZE_METHOD = "summarize_ranges"
    TRAP_PARAMS = Tuple[float, float, float, float]
    TRI_PARAMS = Tuple[float, float, float]
    LOW = "Low",
    MEDIUM = "Medium"
    HIGH = "High"
    FOU_VERIFY_PREVIEW_PNG = "fou_preview.png"