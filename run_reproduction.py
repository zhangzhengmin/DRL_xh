"""Reproduce LC and LC-initialized HC on the committed monthly order fixtures."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['lc', 'staged'], required=True)
    parser.add_argument('--month', type=int, choices=range(1, 13), required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lc-episodes', type=int, default=1000)
    args = parser.parse_args()
    if args.lc_episodes < 10:
        parser.error('Use at least 10 LC episodes; publication default is 1000.')
    if os.environ.get('PYTHONHASHSEED') != '0':
        parser.error('Set PYTHONHASHSEED=0 before launching Python for reproducible routing.')
    import numpy as np
    import torch
    from environment.class_public import load_config
    from agent.training_utils import order_instance_path
    torch.set_num_threads(1)
    p = load_config()
    p['experiment'].update(mode='long', month=args.month, seed=args.seed,
                           episodes=args.lc_episodes, device='cpu', visdom=False)
    p['paths']['ppo_output_dir'] = 'result/reproduction/lc'
    p['paths']['staged_hybrid_output_dir'] = 'result/reproduction/staged'
    output = Path('result/reproduction')
    output.mkdir(parents=True, exist_ok=True)
    stem = f'{args.stage}_m{args.month:02d}_seed{args.seed}'
    fixture = order_instance_path(p, p['experiment']['item_scenario'], args.month)
    manifest = dict(stage=args.stage, month=args.month, seed=args.seed, status='running',
                    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    parameters=p, fixture=str(fixture.relative_to(Path.cwd())),
                    fixture_sha256=hashlib.file_digest(fixture.open('rb'), 'sha256').hexdigest(),
                    hash_seed=os.environ['PYTHONHASHSEED'])
    path = output / f'{stem}_manifest.json'
    path.write_text(json.dumps(manifest, indent=2))
    started = time.perf_counter()
    try:
        if args.stage == 'lc':
            from agent.ppo.train import train
        else:
            from agent.ppo.train_staged_hybrid import train
        result = train(p)
        manifest.update(status='completed', result=str(result))
    except BaseException as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['elapsed_seconds'] = time.perf_counter() - started
        path.write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
