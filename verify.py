"""Verify archived statistics and numerical examples without starting training."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIGURES = (
    'figures/fig1/draw_fig1.py',
    'experiments/mathematical/draw_fig2.py',
    'figures/fig3/draw_fig3.py',
    'figures/fig4/draw_fig4.py',
)


def run(*args):
    print('\n>>>', ' '.join(args), flush=True)
    env = os.environ.copy()
    env.pop('PYTHONOPTIMIZE', None)  # several table checks use assertions
    env.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONUTF8='1')
    subprocess.run([sys.executable, '-B', *args], cwd=ROOT, env=env, check=True)


def verify_inputs():
    manifest = (ROOT / 'analysis_inputs.sha256').read_text(encoding='utf-8').splitlines()
    for entry in manifest:
        expected, name = entry.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Input checksum mismatch for {name}')
    print(f'Validated {len(manifest)} analysis input checksums.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resample', action='store_true',
                        help='Regenerate the 2,500 numerical draws for Figure 2.')
    parser.add_argument('--loss', action='store_true',
                        help='Run the PyTorch CPU examples and gradient diagnostic.')
    parser.add_argument('--figures', action='store_true',
                        help='Render the available panels as preview PNGs.')
    args = parser.parse_args()
    verify_inputs()
    run('experiments/mathematical/reproduce.py', *(['--resample'] if args.resample else []))
    run('experiments/single_cell/verify.py')
    run('experiments/cdrp/verify.py')
    run('experiments/cdrp/paired_test.py')
    if args.loss:
        run('-m', 'psae.check_loss')
    if args.figures:
        for fig in FIGURES:
            run(fig, '--preview')
    print('\nCompleted all requested checks.')


if __name__ == '__main__':
    main()
