from enums.config import ConfigEnum
from pathlib import Path
from src import DataLoader, VerifyFOU

def main():
    loader = DataLoader(ConfigEnum)
    loader.run_data_loader(ConfigEnum.DATA_LOADER_VISUALIZE_METHOD.value)
    verify_fou = VerifyFOU()
    dataset_path = (
        Path(ConfigEnum.FINAL_DATASET_PATH.value)
        / ConfigEnum.FINAL_DATASET_SHEET_NAME.value
    )
    working_df, stats = verify_fou.load_working_stats(dataset_path, sheet_name=ConfigEnum.FINAL_SHEET_NAME.value)
    print(f"Working line number: {len(working_df)}", flush=True)
    verify_fou.verify_sets(working_df, stats, fou_ratio=0.15, lmf_peak=0.85)

if __name__ == "__main__":
    main()