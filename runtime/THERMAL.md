# Thermal-aware CPU video jobs (HOME WSL2)

This is the reusable source successor of the R6 job-local guarded_render.py / bounded_run.py used on HOME. It extends that same supervisor/worker loop; no monitoring daemon, alternate render pipeline, GPU-control service or additional sensor provider. The existing Roop video pipeline owns input/model identity, per-frame atomic checkpoints and verified output publication. CoreShield R224 owns hardware sampling and thermal cooldown.

## Fleet consumer pin

- [Platform Contracts workstation protection, main 558d6a4c6892a6f9da3b15bac8597809dc70b4f4](https://github.com/kyousuke33/TNSuite-Platform-Contracts/blob/558d6a4c6892a6f9da3b15bac8597809dc70b4f4/contracts/project-delivery/tnsuite.fleet-runner-placement-handoff.v1.md), merged PR #660.
- [CoreShield telemetry consumer binding 385bc4884247c9034541082d7e56ea73cfba0253](https://github.com/kyousuke33/TNSuite-CoreShield/blob/385bc4884247c9034541082d7e56ea73cfba0253/docs/10_ARCHITECTURE/HARDWARE_TELEMETRY_CONSUMER_V1.md). Installed R224 v0.2.71.0 source 65acaf2, same-user HOME Windows/WSL2.
- TNSuite Agent Skills v0.1.20 (27cd78fd6142b81510444555c85a9987d0143f24), behavior-hardening, systematic-debugging, test-design, verification-before-completion. Current HOME skill checkout matches this release. No new skill release required to consume a newer project-specific contract.
- Caller must already have authorized workload ownership, exact source, resource capacity/lease and authorized inputs. This guard does not issue leases, broaden rights, or replace the canonical Fleet selector. Global consumer/runtime pins and OFFICE qualification are not changed by this project-local binding.

## Usage

Run from the exact admitted Roop checkout containing both runtime scripts and the intended checkpoint-compatible pipeline. Reuse the existing qualified Python environment, models and ffmpeg PATH. Example, only after job-specific capacity/lease checks and using actual budget rather than copying the example values:

```sh
/path/to/existing/venv/bin/python runtime/guarded_render.py \
  --cpus 0,2,4,6 --min-free-ram-mib 3000 --reserve-ram-mib 512 \
  --min-free-disk-mib 1024 --max-host-cpu 70 \
  --deadline-seconds 1800 --resume-window-seconds 120 --max-resumes 2 -- \
  -s source.jpg -t target.mp4 -o unique-output.mp4 --keep-fps
```

All media paths must be authorized and output must not already exist. The guard supplies CPU-only provider, thread count, CUDA visibility and keep-frames; do not pass provider/thread options or an NVENC encoder. Existing supported processor/model/dual/reference/protection arguments may be passed unchanged. Set actual RAM/disk/headroom according to the model and current workload. Explicit CPU affinity is a hard upper bound inherited by the worker process tree; the existing ONNX runtime wrapper limits session threads/spinning. No system clock, driver, fan, affinity of unrelated processes or privilege change.

## State and recovery

- CONTINUE: only live, fresh, same-user reader, matching exit/action, complete thermal coverage, valid sensor thresholds and independent RAM/disk/CPU preflight permit launch. Existing workload is checked against reserve RAM and disk floors.
- REDUCE_LOAD: stop only the new-session owned child through its existing SIGINT/checkpoint path; no new work is started while WARNING. After CoreShield cooldown and two advancing NORMAL samples from the same producer, independently recheck capacity, then restart the same job with at most half the preceding CPU affinity and one inference thread. At minimum budget, wait rather than attempting unsafe hot reconfiguration.
- PAUSE / HOLD: stop additional owned work through the same checkpoint path. No OS freeze, no process control of an already-running unrelated/other-agent render. Missing, malformed, stale or denied reader is HOLD. Resume requires CoreShield resume_allowed, two advancing healthy snapshots and unchanged source/input/model file identity. A changed producer resets the confirmation pair. No automatic replay after forced/uncertain exit or existing published output.
- Worker interruption must settle its private process group and exit130 or SIGINT for automatic replay. Bounded SIGINT/TERM/KILL applies only to the exclusively guard-started process group; uncertain cleanup is logged and disallows resume. Existing output/checkpoints retained. Overall deadline and finite resume attempts; exit75 indicates held work (not render success). Natural exit0 additionally requires output existence; pipeline owns media verification.
- Telemetry is advisory, not cryptographic authorization. NORMAL is not enough RAM/VRAM. No arbitrary termination, background polling outside this job or thermal threshold changes. GPU job throttling, native Windows and standard-token AMD are outside this CPU WSL2 qualification; do not claim a universal Fleet enforcement gate.

## Evidence 2026-12-04

Existing R6 job-local predecessor: 57 live allowed samples over 16:49:07–16:57:32 UTC, CPU 56.28–75.00 C, 4-logical-CPU budget and 2-thread limiter; progress 452/452, encode success, candidate output 1,995,362 bytes, previous guard/worker PIDs no longer running. It did not encounter WARNING/CRITICAL; no forced heating. Existing R6 dirty worktree and result left untouched. That job used the earlier binary-only guard, not this successor. Source tests use controlled sensor fixtures and owned lightweight subprocesses; no duplicate AI render. Actual Windows-native R224 reader JSON at 17:00:24 UTC accepted by this exact WSL Python decoder (CPU58.75C GPU51C, exit0). Direct RDC WSL PowerShell command rejected by remote parser in this session; new guard live reader subprocess and real video warning/critical/recovery not yet end-to-end qualified. Never bypass a denied command or substitute evidence-only readings for live admission.
