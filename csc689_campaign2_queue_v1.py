"""Sequential, resumable launcher for the existing FROZEN CSC689 Campaign 2.

Usage (from the CSC689 project directory):
    python csc689_campaign2_queue_v1.py --graph c2_n8_seed50519
    python csc689_campaign2_queue_v1.py --all

Does not change the protocol, runner, experiments, or V1 decision policy.
Each item invokes the existing four-arm --run command. The existing runner
owns individual training/validation checkpoints; this launcher merely queues
runs, skips fully complete units, logs output, and stops on errors.
"""

import argparse
import datetime as dt
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('results/csc689_campaign2_v1')
PROTOCOL = ROOT / 'frozen_protocol_and_graphs.json'
RUNNER = Path('csc689_campaign2_runner_v1.py')


def read_protocol():
    if not PROTOCOL.is_file():
        raise RuntimeError('Frozen protocol not found. Run --prepare on the existing runner first.')
    proto = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    if proto.get('status') != 'locked_before_campaign2_test':
        raise RuntimeError('Unexpected protocol status: refusing to proceed.')
    if not proto.get('new_test_graphs') or not proto.get('methods') or not proto.get('environments') or not proto.get('arms'):
        raise RuntimeError('Frozen protocol is missing its required experiment matrix.')
    return proto


def final_path(graph_id, restart, method, env, arm):
    return ROOT / 'new_heldout' / f'{graph_id}_r{restart}_{method}_{env}_{arm}_final.json'


def completed_unit(proto, graph_id, method, env, restart):
    """Only skip a unit if all four finals match the original locked identity."""
    for arm in proto['arms']:
        path = final_path(graph_id, restart, method, env, arm)
        if not path.exists():
            return False
        try:
            row = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Cannot read final checkpoint {path}: {exc}') from exc
        expected = {
            'version': proto['version'],
            'original_manifest_sha256': proto['original_manifest_sha256'],
            'graph_id': graph_id, 'optimizer': method, 'environment': env,
            'restart': restart, 'arm': arm, 'kind': 'new_heldout',
            'settings': proto['settings'],
        }
        for key, value in expected.items():
            if row.get(key) != value:
                raise RuntimeError(f'Final checkpoint identity mismatch ({key}) in {path}')
        ratio = row.get('ratio')
        if not isinstance(ratio, (int, float)) or not math.isfinite(ratio):
            raise RuntimeError(f'Invalid ratio in {path}')
        expected_validation = (0 if env == 'ideal' else
                               proto['settings']['validation_repeats'] *
                               proto['settings']['validation_shots_per_repeat'])
        if row.get('validation_shots') != expected_validation:
            raise RuntimeError(f'Wrong validation count in {path}')
    return True


def queue_units(proto, selected_graph_ids, restart):
    for graph_id in selected_graph_ids:
        for method in proto['methods']:
            for env in proto['environments']:
                yield graph_id, method, env, restart


def write_line(message, log):
    print(message, flush=True)
    log.write(message + '\n')
    log.flush()


def run_command(command, log):
    """Run serially and tee all stdout/stderr to the console and durable log."""
    child = None
    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in child.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        return child.wait()
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise
    finally:
        if child is not None and child.stdout is not None:
            child.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--graph', help='Complete only this frozen graph first')
    choice.add_argument('--all', action='store_true', help='Complete both frozen graphs')
    parser.add_argument('--restart', type=int, default=0, choices=(0, 1),
                        help='Prespecified restart (default 0)')
    parser.add_argument('--dry-run', action='store_true', help='Show planned and skipped units without executing')
    args = parser.parse_args()
    if not RUNNER.is_file():
        parser.error(f'Missing existing Campaign 2 runner: {RUNNER}')
    proto = read_protocol()
    graph_ids = [rec['id'] for rec in proto['new_test_graphs']]
    if args.graph and args.graph not in graph_ids:
        parser.error(f'Graph not in frozen protocol. Allowed: {", ".join(graph_ids)}')
    chosen = graph_ids if args.all else [args.graph]
    units = list(queue_units(proto, chosen, args.restart))
    todo = [(g, m, e, r) for g, m, e, r in units if not completed_unit(proto, g, m, e, r)]
    print(f'Frozen Campaign 2: {len(units)} selected units, {len(units)-len(todo)} complete, {len(todo)} remaining.', flush=True)
    if args.dry_run:
        for g, m, e, r in units:
            state = 'SKIP' if (g, m, e, r) not in todo else 'RUN'
            print(f'{state}  {g}  {m}  {e}  restart={r}')
        return
    logs = ROOT / 'queue_logs'
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / ('queue_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '.log')
    with log_path.open('a', encoding='utf-8') as log:
        write_line(f'LOG: {log_path}', log)
        write_line(f'Frozen Campaign 2; restart={args.restart}; graph(s)={", ".join(chosen)}', log)
        for index, (graph_id, method, env, restart) in enumerate(todo, start=1):
            # Re-read checkpoint identities before every launch for safe resume.
            if completed_unit(proto, graph_id, method, env, restart):
                write_line(f'ALREADY FINISHED {index}/{len(todo)}: {graph_id} {method} {env}', log)
                continue
            write_line(f'\nRUN {index}/{len(todo)}: {graph_id}, {method}, {env}, restart={restart}', log)
            cmd = [sys.executable, str(RUNNER), '--run', '--graph-id', graph_id,
                   '--optimizer', method, '--environment', env, '--restart', str(restart)]
            started = time.perf_counter()
            exit_code = run_command(cmd, log)
            elapsed = time.perf_counter() - started
            if exit_code != 0:
                write_line(f'STOPPED on error (exit {exit_code}) after {elapsed:.1f}s; previous checkpoints remain safe.', log)
                raise SystemExit(exit_code)
            if not completed_unit(proto, graph_id, method, env, restart):
                write_line('STOPPED: the runner exited successfully but one or more final checkpoints are missing.', log)
                raise SystemExit(2)
            write_line(f'PASSED {index}/{len(todo)} in {elapsed:.1f}s', log)
        write_line('\nQUEUE COMPLETE. Check results/csc689_campaign2_v1/new_heldout/summary.csv', log)
    print(f'Full log saved: {log_path}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nQueue interrupted. Rerun the same command to resume safely.', file=sys.stderr)
        raise SystemExit(130)
