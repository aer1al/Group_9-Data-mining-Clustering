"""Optional Weights & Biases logging; safe no-op when not installed/configured."""
from __future__ import annotations
import os


def log_results(rows: list[dict], experiment: str) -> str:
    """Log rows to public W&B if WANDB_MODE=online (requires login).

    Does not claim a run was uploaded when W&B is absent/disabled.
    """
    if os.environ.get('WANDB_MODE', 'disabled').lower() != 'online':
        return 'disabled (set WANDB_MODE=online and wandb login to upload)'
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError('Install pip install wandb before online logging') from exc
    project = os.environ.get('WANDB_PROJECT', 'hcmus-finch-reproduction')
    with wandb.init(project=project, name=experiment, job_type='experiment') as run:
        for row in rows:
            run.log({k: v for k, v in row.items() if isinstance(v, (float, int))})
        return str(run.url)
