"""Stop only the original Head 1 night launch in this CED checkout, on this node."""
import os
from pathlib import Path
import signal
import socket
import sys
import time

ROOT = Path.cwd()
RUN = ROOT / 'exp/head1/head1_16k_9h'
SCRIPT = ROOT / 'scripts/head1/night.sh'


def targets():
    result = {}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            argv = (proc / 'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
            if len(argv) < 3 or not (proc / 'cwd').samefile(ROOT):
                continue
            role = None
            if argv[-2:] == ['--worker', 'run'] and argv[-3] == str(SCRIPT):
                if Path(argv[0]).name in {'bash', 'timeout'}:
                    role = 'wrapper'
            elif argv[-2:] == ['src/head1/night.py', 'run'] and Path(argv[0]).name.startswith('python'):
                env = (proc / 'environ').read_bytes().split(b'\0')
                if os.fsencode(f'NIGHT_DIR={RUN}') in env:
                    role = 'launcher' if 'torch.distributed.run' in argv else 'rank'
            if role:
                result[int(proc.name)] = role
        except (OSError, ValueError):
            continue
    return result


def stop():
    live = targets()
    print(socket.gethostname(), 'head1_16k_9h', live, flush=True)
    if not live:
        print('NO_LOCAL_MATCH (only this host was inspected)')
        return
    # Signal the launcher first so the elastic agent can cleanly stop all ranks.
    for role in ('launcher', 'wrapper', 'rank'):
        for pid, actual in targets().items():
            if role != actual:
                continue
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for _ in range(40 if role == 'launcher' else 12):
            if not targets():
                print('STOPPED head1_16k_9h')
                return
            time.sleep(0.5)
    sys.exit(f'Check remaining matched PIDs manually: {targets()}')


if __name__ == '__main__':
    stop()
