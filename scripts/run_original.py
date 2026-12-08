"""Paper datasets, AFTER python -m scripts.download_datasets."""
import argparse
from src.experiments import run_original_paper_dataset

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mice', 'mnist10k'], required=True)
    args = parser.parse_args()
    print(run_original_paper_dataset(args.dataset).to_string(index=False))
