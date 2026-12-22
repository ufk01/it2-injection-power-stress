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
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    FOU_VERIFY_PREVIEW_PNG = "fou_preview.png"
    POWER_COL = "fld_InsActPowerTotal"
    CURRENT_COL = "fld_InsCurTotal"
    THD_COL = "fld_InsTHDCurrentTotal"
    HARMONIC_ANOMALY = "Harmonic Anomaly"
    RULE_ID_01 = "R01_HARMONIC_SEVERE"
    RULE_01_DESCRIPTION = "High current + high THD: severe harmonic stress"
    RULE_ID_02 = "R02_HARMONIC_LOAD"
    RULE_02_DESCRIPTION = "High power + high THD: harmonic distortion under load"
    RULE_ID_03 = "R03_HARMONIC_MED_LOAD"
    RULE_03_DESCRIPTION = "Mid-range current + high THD: a harmonic condition requiring attention"
    RULE_ID_04 = "R04_HARMONIC_LOW_LOAD"
    RULE_04_DESCRIPTION = "High THD at low load: grid/filter or measurement anomaly"
    HIGH_STRESS = "High Stress"
    RULE_ID_05 = "R05_HIGH_STRESS_FULL"
    RULE_05_DESCRIPTION = "High power and current + moderate THD: thermal/electrical stress"
    RULE_ID_06 = "R06_HIGH_STRESS_CLEAN"
    RULE_06_DESCRIPTION = "High power and current + low THD: clean, high-load performance"
    RULE_ID_07 = "R07_HIGH_CURRENT_ONLY"
    RULE_07_DESCRIPTION = "High current + medium THD"
    ELEVATED = "Elevated"
    RULE_ID_08 = "R08_ELEVATED_MED_THD"
    RULE_08_DESCRIPTION = "All metrics are at a medium level"
    RULE_ID_09 = "R09_ELEVATED_POWER_CUR"
    RULE_09_DESCRIPTION = "Medium power + high current (possibility of phase imbalance/reactive power)"
    RULE_ID_10 = "R10_ELEVATED_THD_ONLY"
    RULE_10_DESCRIPTION = "Moderate THD at low load"
    NORMAL = "Normal"
    RULE_ID_11 = "R11_NORMAL_CLEAN"
    RULE_11_DESCRIPTION = "Low power, current, and THD: nominal operation"
    RULE_ID_12 = "R12_NORMAL_MED_CLEAN"
    RULE_12_DESCRIPTION = "Medium power/current + low THD: stable output"
    OUTPUT_XLSX = "working_it2_inference.xlsx"
    SUMMARY_OUTPUT_CSV = "defuzzification_summary.csv"
    