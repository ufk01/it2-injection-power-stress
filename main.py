from enums.config import ConfigEnum
from src import DataLoader

def main():
    loader = DataLoader(ConfigEnum)
    loader.run_data_loader(ConfigEnum.DATA_LOADER_VISUALIZE_METHOD.value)
                

if __name__ == "__main__":
    main()