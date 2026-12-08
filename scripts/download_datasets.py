"""Usage: python -m scripts.download_datasets --only mice|mnist|both"""
import argparse
from src.data import download_original_data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--only',choices=['mice','mnist','both'],default='mice')
    args=p.parse_args()
    download_original_data(only=args.only)
