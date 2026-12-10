"""Campaign 4 validation-worker compatibility launcher (NO scientific changes).

This addresses the original frozen Campaign 4 runner's argparse mismatch:
its validation code routes C3's `--worker` subprocess to the C4 script,
but the C4 parser mistakenly excludes `--worker` from its required
mutually-exclusive mode group. A worker therefore fails with exit code 2.

This launcher does NOT modify the frozen C4 runner, manifest, selection policy,
scientific source hashes, checkpoints, or simulation settings. It redirects
only *C4 runner child processes* (`--run`, `--worker`) back into this launcher.
It passes ordinary top-level modes into the original C4 main() unchanged.

Commands, from the project directory:
    python csc689_campaign4_resume_launcher_v1.py --launcher-self-test
    python csc689_campaign4_resume_launcher_v1.py --pilot
    python csc689_campaign4_resume_launcher_v1.py --queue
    python csc689_campaign4_resume_launcher_v1.py --status

Once using this launcher, use it for all C4 runs/resumptions.
The pre-existing pilot training checkpoint is reused as-is.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import csc689_campaign4_runner_v1 as c4

THIS_SCRIPT = Path(__file__).resolve()
FROZEN_C4_SCRIPT = Path(c4.__file__).resolve()
REAL_POPEN = subprocess.Popen


def redirect_c4_command(command):
    """Replace only child invocations of C4 --run/--worker; preserve all args."""
    if not isinstance(command, (list, tuple)) or len(command) < 3:
        return command
    try:
        destination = Path(os.fspath(command[1])).resolve()
    except (OSError, TypeError, ValueError):
        return command
    if destination != FROZEN_C4_SCRIPT:
        return command
    if '--run' not in command[2:] and '--worker' not in command[2:]:
        return command
    return [command[0], str(THIS_SCRIPT), *command[2:]]


def routed_popen(command, *args, **kwargs):
    return REAL_POPEN(redirect_c4_command(command), *args, **kwargs)


def worker_main():
    """Replicate the C4 handler, bypassing only its CLI exclusivity oversight."""
    parser = argparse.ArgumentParser(description='C4 validation subprocess worker')
    parser.add_argument('--worker', action='store_true', required=True)
    parser.add_argument('--kind', choices=('development_pilot', 'new_heldout'), required=True)
    parser.add_argument('--graph-id', required=True)
    parser.add_argument('--depth', type=int, choices=(1, 2), required=True)
    parser.add_argument('--environment', choices=(c4.ENVIRONMENT,), required=True)
    parser.add_argument('--arm', choices=c4.ARMS, required=True)
    parser.add_argument('--validation-repeat', type=int, required=True)
    parser.add_argument('--optimizer', choices=c4.METHODS, required=True)
    parser.add_argument('--restart', type=int, choices=(0, 1, 2), required=True)
    args = parser.parse_args()

    if not 0 <= args.validation_repeat < c4.VAL_REPS:
        parser.error('Validation repeat must be 0..4')
    if args.kind == 'development_pilot':
        expected = ('n8_seed3', 1, c4.ENVIRONMENT, 'COBYLA', 0)
        actual = (args.graph_id, args.depth, args.environment, args.optimizer, args.restart)
        if actual != expected:
            parser.error('Unexpected development pilot worker configuration')
    else:
        unit = (args.graph_id, args.depth, args.environment, args.optimizer, args.restart)
        if unit not in set(c4.planned_units()):
            parser.error('Validation worker is outside frozen C4 study matrix')

    protocol = c4.locked()  # validates source hashes, frozen graph/protocol identity
    c3 = c4.configure_science()
    c4.bind_context(c3, args.optimizer, args.restart)
    c3.validation_worker(protocol, args)


def self_check():
    # No Qiskit and no experimental data are required for this check.
    example = [sys.executable, str(FROZEN_C4_SCRIPT), '--worker', '--depth', '1']
    assert redirect_c4_command(example) == [sys.executable, str(THIS_SCRIPT), '--worker', '--depth', '1']
    example = [sys.executable, str(FROZEN_C4_SCRIPT), '--run', '--depth', '2']
    assert redirect_c4_command(example) == [sys.executable, str(THIS_SCRIPT), '--run', '--depth', '2']
    other = [sys.executable, str(FROZEN_C4_SCRIPT), '--prepare']
    assert redirect_c4_command(other) == other
    assert redirect_c4_command('unrelated-command') == 'unrelated-command'
    print('PASS: --worker and --run routes redirect to compatibility launcher')
    print('PASS: frozen C4 script, non-worker commands, and experiment settings untouched')
    print('PASS: no quantum simulation or checkpoint edits in this launcher self-test')


def main():
    if '--worker' in sys.argv[1:]:
        worker_main()
        return

    if sys.argv[1:] == ['--launcher-self-test']:
        self_check()
        return

    # This intercepts both the C4 --queue -> C4 --run child and the
    # C3.validate -> C4 --worker child without editing frozen source files.
    subprocess.Popen = routed_popen
    c4.main()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Saved C4 checkpoints remain reusable.', file=sys.stderr, flush=True)
        raise SystemExit(130)
