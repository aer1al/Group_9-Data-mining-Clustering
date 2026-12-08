"""Run reproducible offline experiments from project root: python -m scripts.run_all"""
from src.experiments import run_main, run_ablation, run_new


def main():
    for title, fn in [('MAIN: WINE + DIGITS (proxies)', run_main),
                      ('ABLATION: WINE', run_ablation),
                      ('NEW DATASET: BREAST CANCER', run_new)]:
        print('\n'+'='*70+'\n'+title)
        result = fn()
        cols = ['dataset','method','pred_k','NMI','ARI','ACC','Silhouette']
        print(result[[c for c in cols if c in result.columns]].round(3).to_string(index=False))
    print('\nResults saved to results/*.csv and results/figures/*.png')


if __name__ == '__main__':
    main()
