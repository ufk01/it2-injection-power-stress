from enums.config import ConfigEnum
from src.data_loader import DataLoader

def main():
    loader = DataLoader(ConfigEnum)
    df = loader.load_machine_data()
    stats = loader.summarize_ranges(df)
    
    print(f"Total rows uploaded: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    for col, col_stats in stats.items():
        print(f"\n--- {col} ---")
        for key, val in col_stats.items():
            if isinstance(val, float):
                print(f"  {key}: {val:.4f}")
            else:
                print(f"  {key}: {val}")
                
                
                

if __name__ == "__main__":
    main()