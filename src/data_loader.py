import pandas as pd
from enum import Enum
from pathlib import Path
from typing import Optional

class DataLoader:
    
    def __init__(self,  config_enum: Enum):
        self.config_enum = config_enum
        self.dataset_dir = config_enum.FINAL_DATASET_PATH.value
        self.file_name = config_enum.FINAL_DATASET_SHEET_NAME.value

    def resolve_dataset_file(self,dataset_dir: str, file_or_sheet: str) -> Path:
        """
        Resolve the full path to a dataset file or sheet within a given directory.
        """
        base_path = Path(dataset_dir)
        target = Path(file_or_sheet)
        if target.suffix:
            full_path = base_path / target
        else:
            full_path = base_path / f"{file_or_sheet}.xlsx"
        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {full_path}")
        return full_path

    def detect_time_column(self, df: pd.DataFrame, time_col: Optional[str] = None) -> Optional[str]:
        """
        If a time column is specific, returns it if it exists in the DataFrame. Otherwise, try to detect a time column from common names.
        """
        if time_col and time_col in df.columns:
            return time_col
        for col in self.config_enum.COMMON_TIME_COLS.value:
            if col in df.columns and col not in self.config_enum.REQUIRED_COLUMNS.value:
                return col
        return None

    def load_machine_data(self, sheet_name: Optional[str] = None, time_col: Optional[str] = None) -> pd.DataFrame:
        """
        Reads cleaned Excel data, adjusts data types, and removes rows with missing values.
        """
        file_path = self.resolve_dataset_file(self.dataset_dir, self.file_name)
        read_kwargs = {}
        if sheet_name is not None:
            read_kwargs['sheet_name'] = sheet_name
        df = pd.read_excel(file_path, **read_kwargs)
        if isinstance(df, dict):
            first_sheet = next(iter(df))
            df = df[first_sheet]
        missing = [col for col in self.config_enum.REQUIRED_COLUMNS.value if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        detected_time = self.detect_time_column(df, time_col)
        if detected_time:
            df[detected_time] = pd.to_datetime(df[detected_time], errors='coerce')
            df = df.dropna(subset=[detected_time])
        for col in self.config_enum.REQUIRED_COLUMNS.value:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=self.config_enum.REQUIRED_COLUMNS.value).reset_index(drop=True)
        return df


    def summarize_ranges(self, df: pd.DataFrame) -> dict:
        """
        It extracts statistics to determine the boundaries of the membership function (UMF/LMF).
        """
        summary = {}
        for col in self.config_enum.REQUIRED_COLUMNS.value:
            series = df[col]
            q25 = float(series.quantile(0.25))
            q50 = float(series.quantile(0.50))
            q75 = float(series.quantile(0.75))
            summary[col] = {
                "count": int(series.count()),
                "min": float(series.min()),
                "max": float(series.max()),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "25%": q25,
                "50%": q50,
                "75%": q75
            }
        return summary
        
        
        