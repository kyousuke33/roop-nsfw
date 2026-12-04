"""Job-local CoreShield guard for the existing CPU video checkpoint pipeline."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

SCHEMA = 'tnsuite.coreshield.hardware-telemetry.v1'
PLATFORM_CONTRACT = '558d6a4c6892a6f9da3b15bac8597809dc70b4f4'
POWERSHELL = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
READER_COMMAND = (
    '$r=Join-Path ([Environment]::GetFolderPath("LocalApplicationData")) '
    '"TNSuite\\CoreShield Personal\\Read-HardwareTelemetry.ps1"; '
    'if (!(Test-Path -LiteralPath $r -PathType Leaf)) { exit 2 }; '
    '& powershell.exe -NoProfile -NonInteractive -File $r; exit $LASTEXITCODE'
)
EXIT_ACTION = {0: 'CONTINUE', 1: 'REDUCE_LOAD', 2: 'HOLD', 3: 'PAUSE'}
HOLD_EXIT = 75


@dataclass(frozen=True)
class Sample:
    action: str
    reason: str
    stamp: str = ''
    producer: tuple = ()
    readings: tuple = ()
    expires: str = ''


def utc(s):
    parsed = datetime.fromisoformat(s.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('timezone required')
    return parsed.astimezone(timezone.utc)


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def decode_sample(code, text, now=None):
    """Treat reader output as advisory data, never as an authority token."""
    now = now or datetime.now(timezone.utc)
    try:
        if len(text) > 262144:
            raise ValueError('snapshot size')
        f = json.loads(text)
        action = f['action']
        if (f['schema'] != SCHEMA or f['evaluation_mode'] != 'LIVE_SAME_USER'
                or EXIT_ACTION.get(code) != action
                or type(f['coverage_complete']) is not bool or type(f['resume_allowed']) is not bool):
            raise ValueError('reader contract')
        stamp, expiry = utc(f['timestamp_utc']), utc(f['valid_until_utc'])
        pid, started = f['producer_pid'], utc(f['producer_started_utc'])
        if (type(pid) is not int or pid <= 0 or not started <= stamp <= now < expiry
                or (expiry - stamp).total_seconds() > 25):
            raise ValueError('stale or invalid producer')
        readings = f['readings']
        if not isinstance(readings, list) or not 0 < len(readings) <= 512:
            raise ValueError('readings')
        temps = [r for r in readings if r['metric'] == 'temperature']
        if action in ('CONTINUE', 'REDUCE_LOAD'):
            if not f['coverage_complete'] or f.get('policy_error'):
                raise ValueError('incomplete coverage')
            if (sum(r['id'] == 'cpu' for r in temps) != 1
                    or not any(r['id'].startswith('nvml:') for r in temps)):
                raise ValueError('required sensors')
            for r in temps:
                v, w, c = r['value'], r['warning'], r['critical']
                at, until = utc(r['observed_utc']), utc(r['valid_until_utc'])
                if (r['availability'] != 'AVAILABLE' or r['unit'] != 'C'
                        or not all(number(n) for n in (v, w, c))
                        or not 0 < v <= 150 or not 25 <= w < c <= 115
                        or not at <= stamp <= now < until or (until - at).total_seconds() > 90
                        or r['state'] not in ('NORMAL', 'WARNING')
                        or v >= c or (action == 'CONTINUE' and (r['state'] != 'NORMAL' or v >= w))):
                    raise ValueError('unsafe sensor')
            if (action == 'CONTINUE' and (f['state'] != 'NORMAL' or not f['resume_allowed'])
                    or action == 'REDUCE_LOAD' and f['state'] != 'WARNING'):
                raise ValueError('thermal state')
        elif action == 'PAUSE' and f['state'] != 'CRITICAL':
            raise ValueError('critical state')
        return Sample(action, f['state'], stamp.isoformat(), (pid, started.isoformat()), tuple(readings), expiry.isoformat())
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return Sample('HOLD', 'INVALID_OR_STALE_READER')


def read_live():
    try:
        proc = subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', READER_COMMAND],
                              capture_output=True, text=True, encoding='utf-8', timeout=5)
        return decode_sample(proc.returncode, proc.stdout)
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return Sample('HOLD', 'READER_UNAVAILABLE')


def metric(sample, device_id, name, unit):
    values = [r['value'] for r in sample.readings if r.get('id') == device_id
              and r.get('metric') == name and r.get('unit') == unit and r.get('availability') == 'AVAILABLE'
              and number(r.get('value')) and r['value'] >= 0
              and utc(r['observed_utc']) <= datetime.now(timezone.utc) < utc(r['valid_until_utc'])]
    return values[0] if len(values) == 1 else None


def capacity(sample, args, target, output, starting):
    """Additional job-local check, not a substitute for the caller's Fleet lease."""
    try:
        if not sample.expires or utc(sample.expires) <= datetime.now(timezone.utc):
            return False
        host_ram = metric(sample, 'ram', 'available', 'MiB')
        cpu = metric(sample, 'cpu', 'load', '%')
        mem = Path('/proc/meminfo').read_text()
        linux_ram = int(next(s.split()[1] for s in mem.splitlines() if s.startswith('MemAvailable:'))) / 1024
        ram_floor = args.min_free_ram_mib if starting else args.reserve_ram_mib
        disk_floor = args.min_free_disk_mib * 1048576
        return (host_ram is not None and min(host_ram, linux_ram) >= ram_floor
                and (not starting or (cpu is not None and 0 <= cpu <= args.max_host_cpu))
                and all(shutil.disk_usage(p).free >= disk_floor for p in (target.parent, output.parent)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
        return False


def continuity(root, inputs, mask_root=None):
    # Bind the existing pipeline's source and input/model file identities across
    # restarts. The video pipeline remains the owner of content-hashed checkpoints.
    code = [root / 'run.py', root / 'runtime/bounded_run.py', root / 'runtime/guarded_render.py']
    code += sorted((root / 'roop').rglob('*.py'))
    models = sorted(p for p in (root / 'models').glob('*') if p.suffix.lower() in ('.onnx', '.pth'))
    models += sorted((Path.home() / '.insightface/models/buffalo_l').glob('*.onnx'))
    files = list(inputs) + models
    if mask_root is not None:
        files += sorted(mask_root.glob('*.png'))

    def stamp(path):
        st = path.stat()
        return (str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return (tuple((str(p), hashlib.sha256(p.read_bytes()).hexdigest()) for p in code),
            tuple(stamp(p) for p in files))


def log(event, **fields):
    print(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'event': event, **fields}), flush=True)


def group_gone(child):
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        return True
    return False


def stop_owned(child):
    """Interrupt only our new-session child; forced exit never authorizes replay."""
    if child.poll() is None:
        for sig, timeout in ((signal.SIGINT, 8), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass
            try:
                rc = child.wait(timeout=timeout)
                return sig == signal.SIGINT and rc in (130, -signal.SIGINT) and group_gone(child)
            except subprocess.TimeoutExpired:
                continue
    return False


def supervise(read, launch, stop, ready, output_exists, cpus, deadline, resume_window, max_resumes,
              now=time.monotonic, sleep=time.sleep, emit=log):
    """Existing checkpoint stop/restart path; never freeze arbitrary OS processes."""
    child = None
    attempts = 0
    paused_at = None
    first_good = None
    budget = tuple(cpus)
    try:
        while now() < deadline:
            if child is not None and child.poll() is not None:
                return child.returncode if group_gone(child) and (child.returncode != 0 or output_exists()) else 1
            s = read()
            if child is not None and child.poll() is not None:
                return child.returncode if group_gone(child) and (child.returncode != 0 or output_exists()) else 1
            emit('THERMAL', action=s.action, reason=s.reason, snapshot=s.stamp, cpus=list(budget))
            if child is not None:
                if s.action != 'CONTINUE' or not ready(s, False):
                    # WARNING reduces to zero safely, then resumes at a smaller CPU budget.
                    # No new work starts under WARNING/HOLD/PAUSE.
                    if s.action == 'REDUCE_LOAD':
                        budget = budget[:max(1, len(budget) // 2)]
                    settled = stop(child)
                    emit('CHECKPOINT_HOLD', graceful=settled, next_cpus=list(budget))
                    if not settled:
                        emit('STOP_UNSETTLED', pid=child.pid)
                        return HOLD_EXIT
                    child = None
                    if output_exists():
                        return HOLD_EXIT
                    paused_at, first_good = now(), None
            else:
                if output_exists() or now() >= deadline:
                    return HOLD_EXIT
                good = s.action == 'CONTINUE' and ready(s, True)
                if paused_at is None:
                    if not good:
                        return HOLD_EXIT
                    child = launch(budget)
                    emit('START', pid=child.pid, cpus=list(budget))
                else:
                    if attempts >= max_resumes or now() - paused_at >= resume_window:
                        return HOLD_EXIT
                    if not good:
                        first_good = None
                    elif first_good is None or first_good.producer != s.producer:
                        first_good = s
                    elif utc(s.stamp) > utc(first_good.stamp):
                        attempts += 1
                        child = launch(budget)
                        emit('RESUME', pid=child.pid, cpus=list(budget), attempt=attempts)
                        paused_at, first_good = None, None
            sleep(min(5, max(0, deadline - now())))
        return HOLD_EXIT
    finally:
        if child is not None and child.poll() is None:
            stop(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--cpus', required=True, help='Explicit job CPU affinity, e.g. 0,2,4,6')
    parser.add_argument('--min-free-ram-mib', required=True, type=int)
    parser.add_argument('--reserve-ram-mib', required=True, type=int)
    parser.add_argument('--min-free-disk-mib', required=True, type=int)
    parser.add_argument('--max-host-cpu', required=True, type=float)
    parser.add_argument('--deadline-seconds', type=int, default=1800)
    parser.add_argument('--resume-window-seconds', type=int, default=120)
    parser.add_argument('--max-resumes', type=int, default=2)
    parser.add_argument('job', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    job = args.job[1:] if args.job[:1] == ['--'] else args.job
    path_args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    path_args.add_argument('-s', '--source', required=True)
    path_args.add_argument('-t', '--target', required=True)
    path_args.add_argument('-o', '--output', required=True)
    path_args.add_argument('--second-source')
    path_args.add_argument('--dual-reference-map')
    path_args.add_argument('--protection-masks')
    path_args.add_argument('--output-video-encoder', default='libx264', choices=['libx264', 'libx265', 'libvpx-vp9'])
    paths, _ = path_args.parse_known_args(job)
    source, target, output = map(lambda p: Path(p).resolve(), (paths.source, paths.target, paths.output))
    try:
        cpus = tuple(sorted(set(int(i) for i in args.cpus.split(','))))
        if not cpus or not set(cpus) <= os.sched_getaffinity(0):
            raise ValueError('CPU affinity')
        if not (0 < args.reserve_ram_mib <= args.min_free_ram_mib and args.min_free_disk_mib > 0
                and 0 < args.max_host_cpu <= 100 and 0 < args.deadline_seconds <= 86400
                and 0 < args.resume_window_seconds <= 600 and 0 <= args.max_resumes <= 10):
            raise ValueError('budget')
        if not source.is_file() or not target.is_file() or output.exists() or not output.parent.is_dir():
            raise ValueError('input/output')
        if not (mimetypes.guess_type(str(target))[0] or '').startswith('video/'):
            raise ValueError('video only')
        if (any('nvenc' in a.lower() for a in job)
                or any(a.startswith(('--execution-prov', '--execution-thr')) for a in job)):
            raise ValueError('CPU-only guard supplies provider and worker count')
        if not shutil.which('taskset') or not shutil.which('nice'):
            raise ValueError('missing CPU budget tools')
    except (ValueError, OSError, AttributeError) as exc:
        parser.error(str(exc))
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root:
        parser.error('Run from the verified Roop checkout root')
    inputs = [source, target] + [Path(p).resolve() for p in
                                (paths.second_source, paths.dual_reference_map) if p]
    masks = Path(paths.protection_masks).resolve() if paths.protection_masks else None
    try:
        if masks is not None and not masks.is_dir():
            raise ValueError('invalid mask directory')
        original = continuity(root, inputs, masks)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    log('ADMISSION', platform_contract=PLATFORM_CONTRACT, cpus=list(cpus))

    def launch(budget):
        if output.exists() or continuity(root, inputs, masks) != original:
            raise RuntimeError('Source/input/model identity changed; checkpoint retained')
        threads = str(1 if len(budget) < len(cpus) else min(2, len(budget)))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', ROOP_GUARD_THREADS=threads,
                   OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                   TF_NUM_INTRAOP_THREADS=threads, TF_NUM_INTEROP_THREADS=threads)
        cmd = ['nice', '-n', '10', 'taskset', '-c', ','.join(map(str, budget)), sys.executable,
               '-u', str(root / 'runtime/bounded_run.py'), *job,
               '--execution-provider', 'cpu', '--execution-threads', threads, '--keep-frames']
        return subprocess.Popen(cmd, env=env, start_new_session=True)

    def cancel(_sig, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, cancel)
    try:
        rc = supervise(read_live, launch, stop_owned,
                       lambda s, start: capacity(s, args, target, output, start),
                       output.exists, cpus, time.monotonic() + args.deadline_seconds,
                       args.resume_window_seconds, args.max_resumes)
    except KeyboardInterrupt:
        log('CANCEL', reason='OWNER_OR_JOB_CANCEL')
        rc = 130
    except (OSError, RuntimeError) as exc:
        log('HOLD', reason=str(exc))
        rc = HOLD_EXIT
    log('EXIT', code=rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
