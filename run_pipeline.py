from src.config.settings import RAW_DATA_PATH
from src.data.generator import generate_dirty_data
from src.training.pipeline import run_training_pipeline


def main() -> None:
    df = generate_dirty_data(RAW_DATA_PATH, seed=42)
    result = run_training_pipeline(df)
    print(result)


if __name__ == "__main__":
    main()
