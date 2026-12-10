"""Windows-safe I/O launcher for CSC689 Campaign 3 (protocol-preserving).

This is a *runtime I/O workaround*, not a scientific-code update. It imports the
original frozen csc689_campaign3_runner_v1.py, replaces only its checkpoint
JSON writer with a unique-temp-file + retry implementation, and transparently
routes Campaign-3 child/validation worker processes through this launcher too.
The original runner, frozen protocol, and prior results remain unchanged.

Run from the same CSC689 project directory:
    python csc689_campaign3_windows_safe_queue_v1.py --self-test
    python csc689_campaign3_windows_safe_queue_v1.py --status
    python csc689_campaign3_windows_safe_queue_v1.py --queue --size 8

Press Ctrl+C to stop; rerun the exact same --queue command to resume.
Do NOT rerun --prepare, change frozen source files, or delete checkpoints.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

_VERSION = 'C3_WINDOWS_SAFE_CHECKPOINT_IO_V1'
_RETRIES = 12


def safe_atomic_json(path, obj):
    """Write JSON atomically and tolerate transient Windows rename-denials.

    A new same-directory temp name per write avoids reuse of a .tmp filename
    that may still be scanned/locked. Original valid JSON is left untouched
    until os.replace succeeds; no non-atomic in-place fallback is permitted.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=path.parent,
            prefix=f'.{path.name}.', suffix='.tmp', delete=False
        ) as f:
            temp_name = f.name
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())

        for attempt in range(_RETRIES):
            try:
                os.replace(temp_name, path)
                temp_name = None
                return
            except PermissionError as exc:
                if attempt == _RETRIES - 1:
                    raise RuntimeError(
                        f'Checkpoint still locked after {_RETRIES} atomic rename attempts: {path}. '
                        'Existing checkpoint is unchanged; stop other readers/sync software and resume.'
                    ) from exc
                delay = min(0.15 * 2**attempt, 2.0)
                if attempt in (2, 5, 8):
                    print(f'RETRY checkpoint Windows file lock ({attempt + 1}/{_RETRIES}): '
                          f'{path.name}', file=sys.stderr, flush=True)
                time.sleep(delay)
    finally:
        if temp_name is not None:
            try:
                Path(temp_name).unlink(missing_ok=True)
            except PermissionError:
                # An abandoned *unique* temp has no effect on any valid checkpoint.
                pass


def self_test():
    """Runs with standard library only; no Qiskit required."""
    from unittest.mock import patch
    with tempfile.TemporaryDirectory(prefix='c3_io_selftest_') as root:
        dest = Path(root) / 'nested' / 'checkpoint.json'
        original = {'trace': [1, 2], 'value': 10}
        safe_atomic_json(dest, original)
        assert json.loads(dest.read_text(encoding='utf-8')) == original
        real_replace = os.replace
        state = {'calls': 0}

        def flaky(src, dst):
            state['calls'] += 1
            if state['calls'] <= 3:
                raise PermissionError(5, 'Simulated transient Windows access denial')
            return real_replace(src, dst)

        new = {'trace': [1, 2, 3], 'value': 20}
        with patch.object(os, 'replace', side_effect=flaky):
            safe_atomic_json(dest, new)
        assert state['calls'] == 4
        assert json.loads(dest.read_text(encoding='utf-8')) == new

        def always_denied(src, dst):
            raise PermissionError(5, 'Simulated persistent Windows access denial')

        with patch.object(os, 'replace', side_effect=always_denied):
            try:
                safe_atomic_json(dest, {'corrupt': True})
            except RuntimeError as err:
                assert 'Existing checkpoint is unchanged' in str(err)
            else:
                raise AssertionError('Expected hard failure on persistent lock')
        assert json.loads(dest.read_text(encoding='utf-8')) == new
        assert not list(dest.parent.glob('.*.tmp')), 'Orphan temp after self-test'
        print('PASS: atomic checkpoint save, transient-lock retry, persistent-lock safety')
    print('This test does not run simulations or alter Campaign 3 files.')


def main():
    if '--self-test' in sys.argv[1:]:
        self_test()
        return
    if '--prepare' in sys.argv[1:]:
        raise SystemExit('Protocol already frozen. Do NOT rerun --prepare; use --queue or --status.')

    import csc689_campaign3_runner_v1 as c3
    # Original runner still has its original byte-for-byte hash. Its loader will
    # verify the frozen SHA256 before any computation.
    c3.atomic_json = safe_atomic_json

    original_popen = subprocess.Popen
    original_script = Path(c3.__file__).resolve()
    this_script = Path(__file__).resolve()

    def c3_popen(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and len(command) >= 2:
            try:
                target = Path(os.fspath(command[1])).resolve()
            except (TypeError, ValueError, OSError):
                target = None
            if target == original_script and any(
                flag in command[2:] for flag in ('--run', '--worker')
            ):
                # Critical: queue children AND validation subprocesses must
                # inherit this in-memory writer patch, without editing c3.
                command = [command[0], str(this_script), *command[2:]]
        return original_popen(command, *args, **kwargs)

    subprocess.Popen = c3_popen
    if '--queue' in sys.argv[1:]:
        print(f'{_VERSION}: Original frozen runner unchanged. '
              'Using retry-safe checkpoint writes for queue and child workers.', flush=True)
    c3.main()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('INTERRUPTED. Existing checkpoints remain safe; rerun same command.',
              file=sys.stderr, flush=True)
        raise SystemExit(130)
