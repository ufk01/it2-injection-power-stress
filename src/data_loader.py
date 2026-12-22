import pandas as pd
import matplotlib.pyplot as plt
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
    
    def plot_distribution(
        self,
        df: pd.DataFrame,
        bins: int = 50,
        suffix: str = "",
    ) -> Path:
        """
        Plots distributions of required columns and saves the figure.
        """
        metrics_dir_path = Path(self.config_enum.METRICS_DIR.value)
        metrics_dir_path.mkdir(parents=True, exist_ok=True)
        base_name = Path(self.config_enum.DATA_LOADER_PLOT_FILE.value)
        file_name = f"{base_name.stem}{suffix}{base_name.suffix}" if suffix else base_name.name
        output_path = metrics_dir_path / file_name

        cols = self.config_enum.REQUIRED_COLUMNS.value
        fig, axes = plt.subplots(len(cols), 1, figsize=(10, 4 * len(cols)))
        if len(cols) == 1:
            axes = [axes]

        for ax, col in zip(axes, cols):
            series = df[col]
            q25, q50, q75 = series.quantile(0.25), series.quantile(0.50), series.quantile(0.75)
            ax.hist(series, bins=bins, edgecolor="black", alpha=0.75)
            ax.axvline(q25, color="#E6A800", linestyle="--", linewidth=2.2, label=f"Q25: {q25:.2f}")
            ax.axvline(q50, color="#008000", linestyle="--", linewidth=2.4, label=f"Q50: {q50:.2f}")
            ax.axvline(q75, color="#D90429", linestyle="--", linewidth=2.2, label=f"Q75: {q75:.2f}")
            n_count = int(series.count())
            title_suffix = f" ({suffix.strip('_')})" if suffix else ""
            ax.set_title(f"Distribution of {col}{title_suffix} (N={n_count})", fontsize=11, fontweight="bold")
            ax.set_xlabel(col)
            ax.set_ylabel(self.config_enum.COUNT.value)
            ax.grid(axis="y", linestyle=":", alpha=0.4)
            ax.legend()

        plt.tight_layout()
        plt.savefig(output_path, dpi=self.config_enum.DATA_LOADER_PLOT_DPI.value)
        plt.close(fig)
        return output_path

    def run_data_loader(
        self,
        methods: str,
        sheet_name: Optional[str] = None,
        state_col: Optional[str] = "operating_state",
        state_value: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Loads data once, optionally filters by operating state, runs visualize/summarize,
        and returns the loaded DataFrame to avoid double Excel reads.
        """
        df = self.load_machine_data(sheet_name=sheet_name)
        suffix = ""
        if state_value and state_col and state_col in df.columns:
            df = df[df[state_col] == state_value].reset_index(drop=True)
            suffix = f"_{state_value.lower()}"

        if methods == self.config_enum.DATA_LOADER_VISUALIZE_METHOD.value:
            plot_path = self.plot_distribution(df, suffix=suffix)
            print(f"Loaded {len(df)} rows. Plot saved to: {plot_path}")
        elif methods == self.config_enum.DATA_LOADER_SUMMARIZE_METHOD.value:
            stats = self.summarize_ranges(df)
            print(f"Total rows loaded: {len(df)}")
            print(f"Columns: {list(df.columns)}")
            for col, col_stats in stats.items():
                print(f"\n--- {col} ---")
                for key, val in col_stats.items():
                    print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")
        else:
            raise ValueError(f"Unknown method: {methods}")

        return df
        
        
        