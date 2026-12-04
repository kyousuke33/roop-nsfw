"""Focused no-model tests of the R224 consumer and existing job lifecycle."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from runtime.guarded_render import decode_sample, Sample, supervise, stop_owned, continuity, HOLD_EXIT

NOW = datetime(2026, 12, 4, 17, 0, tzinfo=timezone.utc)


def frame(action='CONTINUE', state='NORMAL'):
    stamp = NOW - timedelta(seconds=2)
    expiry = stamp + timedelta(seconds=25)
    readings = []
    for ident, v in (('cpu', 60), ('nvml:gpu-a', 50), ('disk:0', 40)):
        readings.append(dict(id=ident, metric='temperature', value=v, warning=75, critical=85,
                             state='NORMAL', unit='C', availability='AVAILABLE',
                             observed_utc=stamp.isoformat(), valid_until_utc=expiry.isoformat()))
    return dict(schema='tnsuite.coreshield.hardware-telemetry.v1', evaluation_mode='LIVE_SAME_USER',
                action=action, state=state, producer_pid=9500, producer_started_utc=(NOW - timedelta(hours=1)).isoformat(),
                timestamp_utc=stamp.isoformat(), valid_until_utc=expiry.isoformat(), coverage_complete=True,
                resume_allowed=action == 'CONTINUE', policy_error=None, readings=readings)


class ReaderTests(unittest.TestCase):
    def test_valid_normal_warning_critical(self):
        d = frame()
        self.assertEqual(decode_sample(0, json.dumps(d), NOW).action, 'CONTINUE')
        d.update(action='REDUCE_LOAD', state='WARNING', resume_allowed=False)
        d['readings'][0].update(value=79, state='WARNING')
        self.assertEqual(decode_sample(1, json.dumps(d), NOW).action, 'REDUCE_LOAD')
        d.update(action='PAUSE', state='CRITICAL')
        self.assertEqual(decode_sample(3, json.dumps(d), NOW).action, 'PAUSE')

    def test_invalid_is_hold(self):
        for mutate in (
            lambda d: d.update(evaluation_mode='EVIDENCE_ONLY'),
            lambda d: d.update(valid_until_utc=(NOW - timedelta(seconds=1)).isoformat()),
            lambda d: d.update(coverage_complete=False),
            lambda d: d.update(resume_allowed=False),
            lambda d: d.update(producer_pid=True),
            lambda d: d['readings'][0].update(value=0),
            lambda d: d['readings'][0].update(value=91),
            lambda d: d['readings'][0].update(value=True),
            lambda d: d['readings'][0].update(availability='UNAVAILABLE'),
            lambda d: d['readings'].pop(1),
            lambda d: d['readings'][0].update(state='BOGUS'),
        ):
            with self.subTest(mutate=mutate):
                d = frame()
                mutate(d)
                self.assertEqual(decode_sample(0, json.dumps(d), NOW).action, 'HOLD')
        self.assertEqual(decode_sample(3, json.dumps(frame()), NOW).action, 'HOLD')
        self.assertEqual(decode_sample(0, 'not JSON', NOW).action, 'HOLD')


class FakeChild:
    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        return self.returncode


class SupervisorTests(unittest.TestCase):
    def scenario(self, actions, blocked=False, graceful=True, output_on_stop=False, max_resumes=2):
        elapsed, launches, stops, events = [0], [], [], []
        pending = iter(actions)
        child = [None]
        published = [False]

        def read():
            try:
                action, stamp, pid = next(pending)
            except StopIteration:
                if child[0] is not None:
                    child[0].returncode = 0
                    published[0] = True
                return Sample('HOLD', 'end')
            return Sample(action, action, (NOW + timedelta(seconds=stamp)).isoformat(), (pid, 'start'))

        def launch(budget):
            launches.append(tuple(budget))
            child[0] = FakeChild(100 + len(launches))
            return child[0]

        def stop(p):
            stops.append(p.pid)
            p.returncode = 130
            child[0] = None
            if output_on_stop:
                published[0] = True
            return graceful

        with patch('runtime.guarded_render.group_gone', return_value=True):
            rc = supervise(read, launch, stop, lambda s, start: not blocked, lambda: published[0],
                           (0, 2, 4, 6), 45, 20, max_resumes, now=lambda: elapsed[0],
                           sleep=lambda n: elapsed.__setitem__(0, elapsed[0] + n),
                           emit=lambda e, **kw: events.append(e))
        return rc, launches, stops, events

    def test_warning_restarts_reduced_only_after_new_samples(self):
        rc, launches, stops, events = self.scenario([
            ('CONTINUE', 0, 1), ('REDUCE_LOAD', 5, 1), ('CONTINUE', 10, 1),
            ('CONTINUE', 10, 1), ('CONTINUE', 20, 1)])
        self.assertEqual((rc, launches, stops), (0, [(0, 2, 4, 6), (0, 2)], [101]))
        self.assertEqual(events.count('RESUME'), 1)

    def test_critical_and_loss_pause_no_resume_until_new_producer_confirmed(self):
        for action in ('PAUSE', 'HOLD'):
            rc, launches, stops, events = self.scenario([
                ('CONTINUE', 0, 1), (action, 5, 1), ('CONTINUE', 10, 1),
                ('CONTINUE', 15, 2), ('CONTINUE', 20, 2)])
            self.assertEqual((rc, launches, stops), (0, [(0, 2, 4, 6)] * 2, [101]))

    def test_preflight_capacity_and_stale_hold(self):
        self.assertEqual(self.scenario([('CONTINUE', 0, 1)], blocked=True)[:3], (HOLD_EXIT, [], []))
        self.assertEqual(self.scenario([('HOLD', 0, 1)])[:3], (HOLD_EXIT, [], []))

    def test_no_restart_after_forced_or_uncertain_stop(self):
        for opts in (dict(graceful=False), dict(output_on_stop=True), dict(max_resumes=0)):
            rc, launches, stops, _ = self.scenario([
                ('CONTINUE', 0, 1), ('PAUSE', 5, 1), ('CONTINUE', 10, 1),
                ('CONTINUE', 15, 1)], **opts)
            self.assertEqual((rc, launches, stops), (HOLD_EXIT, [(0, 2, 4, 6)], [101]))

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process groups')
    def test_owned_interrupt_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / 'checkpoint'
            # The fixture represents a checkpointed worker, not actual thermal load.
            code = ('import pathlib,signal,sys,time; '
                    'signal.signal(signal.SIGINT,lambda *_:sys.exit(130)); '
                    'pathlib.Path(sys.argv[1]).write_text("verified-frame"); '
                    'print("ready",flush=True); time.sleep(15)')
            child = subprocess.Popen([sys.executable, '-c', code, str(marker)],
                                     stdout=subprocess.PIPE, text=True, start_new_session=True)
            try:
                self.assertEqual(child.stdout.readline().strip(), 'ready')
                self.assertTrue(stop_owned(child))
                self.assertEqual(marker.read_text(), 'verified-frame')
                self.assertEqual(child.returncode, 130)
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                    child.wait(timeout=5)
                child.stdout.close()


    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process groups')
    def test_real_owned_checkpoint_stop_and_relaunch(self):
        with tempfile.TemporaryDirectory() as d:
            marker, output = Path(d) / 'checkpoint', Path(d) / 'output'
            workers, budgets = [], []
            elapsed = [0]
            seq = iter([('CONTINUE', 0), ('REDUCE_LOAD', 5),
                        ('CONTINUE', 10), ('CONTINUE', 20)])
            code = ('import pathlib,signal,sys,time; '
                    'signal.signal(signal.SIGINT,lambda *_:sys.exit(130)); '
                    'p=pathlib.Path(sys.argv[1]); o=pathlib.Path(sys.argv[2]); '
                    'resume=p.exists(); '
                    'p.write_text(p.read_text()+";frame2" if resume else "frame1"); '
                    'print("ready",flush=True); '
                    'o.write_text(p.read_text()) if resume else time.sleep(15)')

            def launch(budget):
                budgets.append(tuple(budget))
                p = subprocess.Popen([sys.executable, '-c', code, str(marker), str(output)],
                                     stdout=subprocess.PIPE, text=True, start_new_session=True)
                workers.append(p)
                self.assertEqual(p.stdout.readline().strip(), 'ready')
                if len(workers) == 2:
                    p.wait(timeout=5)
                return p

            def read():
                action, stamp = next(seq)
                return Sample(action, action, (NOW + timedelta(seconds=stamp)).isoformat(), (9500, 'start'))

            try:
                rc = supervise(read, launch, stop_owned, lambda *_: True, output.exists,
                               (0, 2, 4, 6), 60, 30, 1, now=lambda: elapsed[0],
                               sleep=lambda n: elapsed.__setitem__(0, elapsed[0] + n),
                               emit=lambda *_args, **_kw: None)
                self.assertEqual(rc, 0)
                self.assertEqual(budgets, [(0, 2, 4, 6), (0, 2)])
                self.assertEqual(workers[0].returncode, 130)
                self.assertEqual(output.read_text(), 'frame1;frame2')
            finally:
                for p in workers:
                    if p.poll() is None:
                        stop_owned(p)
                    p.stdout.close()

    def test_continuity_rejects_changed_input_or_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'runtime').mkdir()
            (root / 'roop').mkdir()
            for file in ('run.py', 'runtime/bounded_run.py', 'runtime/guarded_render.py', 'roop/core.py'):
                (root / file).write_text('# source')
            media = root / 'input.mp4'
            media.write_bytes(b'original')
            before = continuity(root, [media])
            self.assertEqual(before, continuity(root, [media]))
            media.write_bytes(b'changed')
            after = continuity(root, [media])
            self.assertNotEqual(before, after)
            (root / 'roop/core.py').write_text('# different source')
            self.assertNotEqual(after, continuity(root, [media]))
