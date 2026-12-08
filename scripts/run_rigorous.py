"""python -m scripts.run_rigorous: supplementary FINCH robustness package."""
from src.rigorous import run_everything

def main() -> None:
    """Run all studies, print summaries, and save CSV and independent figures."""
    for name,frame in run_everything().items():
        print('\n'+'='*20+' '+name+' '+'='*20)
        print(frame.round(4).to_string(index=False))
    print('\nSaved to results/rigorous (all observed rows, summaries, charts).')

if __name__=='__main__':main()
