"""CLI: python -m scripts.run_full_scope [--skip-deep]."""
import argparse
from src.full_studies import run_full_offline


def main() -> None:
    """Run paper-table analogues and print compact previews."""
    p=argparse.ArgumentParser(description='FINCH Table 2--6 OFFLINE ANALOGUES, not identical reproduction')
    p.add_argument('--skip-deep',action='store_true',help='Do not run pseudo-label neural net')
    args=p.parse_args()
    for name,frame in run_full_offline(deep=not args.skip_deep).items():
        print('\n'+'='*65+'\n'+name.upper()+' (OUR OFFLINE PROXY DATA)')
        print(frame.round(3).to_string(index=False, max_rows=15))
    print('\nCSV + figures saved in results/full_scope. NOT a measured reproduction of authors datasets.')

if __name__=='__main__':
    main()
