"""Fetch official open-access research paper to paper/paper.pdf if allowed."""
from pathlib import Path
from urllib.request import urlretrieve
url = 'https://arxiv.org/pdf/1902.11266'
dest = Path(__file__).resolve().parents[1] / 'paper' / 'paper.pdf'
if __name__ == '__main__':
    print('Downloading original scientific paper from:', url)
    urlretrieve(url, dest)
    print('Saved:', dest)
