# CI Test Failures (Non-AWS-Outage)

This file records CI failures that appear to be related to OF3 code or infrastructure
(not AWS GPU unavailability).

---

## 2026-08-04

**Run:** [30914218305](https://github.com/aqlaboratory/openfold-3/actions/runs/30914218305)  
**Branch:** `jandom/2026-08/feat/mps-inference`  
**Triggered:** 2026-08-04T13:31:10Z  

### Failed Jobs

| Job | Test | Error |
|-----|------|-------|
| `test-conda (12.1.1-cudnn8-devel-ubuntu22.04, yaml) / test-openfold-docker` | `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]` | `RuntimeError: DataLoader worker (pid(s) 11342) exited unexpectedly` |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | (logs unavailable — 404) | — |

### Root Cause

The DataLoader worker crashed with a bus error inside the Docker container:

```
ERROR: Unexpected bus error encountered in worker. This might be caused by insufficient shared memory (shm).
```

This is **not** an AWS GPU outage. The failure is consistent with the Docker container
having insufficient `/dev/shm` for the DataLoader's shared-memory IPC. Occurs on the
`msa-no_templates-ubiquitin` inference test variant that fetches MSAs from the
ColabFold server before running prediction.

---

## 2026-08-09

**Cause:** External service timeout — ColabFold API (`api.colabfold.com`) connection timed out during the `msa-no_templates-ubiquitin` test. Not an AWS GPU outage; not an OF3 code bug. Two consecutive runs affected.

### Run 1
- **Run ID:** [31293281898](https://github.com/aqlaboratory/openfold-3/actions/runs/31293281898)
- **Time:** 2026-08-09T03:50:49Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 93194112488)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`

### Run 2
- **Run ID:** [31295107418](https://github.com/aqlaboratory/openfold-3/actions/runs/31295107418)
- **Time:** 2026-08-09T04:41:42Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 93198826302)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`

---

## 2026-08-11

**Cause:** External service timeout — ColabFold API (`api.colabfold.com`) connection timed out during the `msa-no_templates-ubiquitin` test. Not an AWS GPU outage; not an OF3 code bug. Two consecutive scheduled runs affected (same pattern as 2026-08-09).

### Run 1
- **Run ID:** [31456689857](https://github.com/aqlaboratory/openfold-3/actions/runs/31456689857)
- **Time:** 2026-08-11T03:52:02Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 93671838497)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`

### Run 2
- **Run ID:** [31459386217](https://github.com/aqlaboratory/openfold-3/actions/runs/31459386217)
- **Time:** 2026-08-11T04:43:45Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 93679698753)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`

---

## 2026-08-12

**Cause:** External service timeout — ColabFold API (`api.colabfold.com`) connection timed out during the `msa-no_templates-ubiquitin` test. Not an AWS GPU outage; not an OF3 code bug. Two consecutive scheduled runs affected (same recurring pattern as 2026-08-09 and 2026-08-11).

### Run 1
- **Run ID:** [31561679174](https://github.com/aqlaboratory/openfold-3/actions/runs/31561679174)
- **Time:** 2026-08-12T03:57:06Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 94005121395)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`

### Run 2
- **Run ID:** [31564740462](https://github.com/aqlaboratory/openfold-3/actions/runs/31564740462)
- **Time:** 2026-08-12T04:53:46Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 94014160549)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`

---

## 2026-08-18

**Cause:** Docker image build failure on the AMD GPU runner. Tests never ran. Logs unavailable (HTTP 404). Not an AWS GPU outage (self-hosted AMD runner, not CUDA/EC2). Single scheduled run affected.

- **Run ID:** [32099159272](https://github.com/aqlaboratory/openfold-3/actions/runs/32099159272)
- **Time:** 2026-08-18T04:26:34Z – 04:36:16Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 95596199605)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU runner)
- **Failed Step:** `Build and push test image` (step 5 of 9; all subsequent steps pending/skipped)
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda` (both skipped — unrelated to this failure)
- **Error:** Logs unavailable (HTTP 404); exact error message not retrievable
- **Assessment:** Failure during Docker build phase before any test code executed. Could be a transient AMD runner/GHCR push issue or a Dockerfile/dependency change that broke the build. Warrants manual inspection if it recurs.

---
## 2026-08-19

**Cause:** Docker image build failure on the AMD GPU runner — same failure pattern as 2026-08-18. Tests never ran. Logs unavailable (HTTP 404). Not an AWS GPU outage (self-hosted AMD runner, not CUDA/EC2). There was also a cancelled run earlier the same day (run 32212447147, triggered at 03:31, cancelled before starting).

- **Run ID:** [32215774633](https://github.com/aqlaboratory/openfold-3/actions/runs/32215774633)
- **Triggered:** 2026-08-19T04:26:36Z (queued for ~10 hours; started 2026-08-19T14:27:09Z)
- **Completed:** 2026-08-19T14:36:43Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 95956906036)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU runner)
- **Failed Step:** `Build and push test image` (step 5; all subsequent steps pending/skipped)
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda` (both skipped — unrelated to this failure)
- **Error:** Logs unavailable (HTTP 404); exact error message not retrievable
- **Assessment:** Same Docker build failure pattern as Aug 18 — two consecutive days. The long queue time (~10 hours) may indicate the runner was busy or unstable. Strongly warrants investigation of the AMD runner and Docker build pipeline.

---
## 2026-08-22

**Cause:** Missing default checkpoint on the AMD/ROCm runner — `openbind-2025-06-30-174k` not found in `/root/.openfold3`. The test fails at config validation (pydantic `ValidationError`) before any model inference runs, indicating `setup_openfold` was not run or failed silently in the CI environment. Not an AWS GPU outage. Two consecutive scheduled runs affected, same error in both.

### Run 1
- **Run ID:** [32549099790](https://github.com/aqlaboratory/openfold-3/actions/runs/32549099790)
- **Time:** 2026-08-22T03:29:13Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 96972765376)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`

### Run 2
- **Run ID:** [32551686139](https://github.com/aqlaboratory/openfold-3/actions/runs/32551686139)
- **Time:** 2026-08-22T04:26:04Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 96979367313)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`

---

## 2026-08-23

**Cause:** Same missing checkpoint error as 2026-08-22 — `openbind-2025-06-30-174k` not found in `/root/.openfold3` on the AMD/ROCm runner. Third consecutive day with this failure. Two scheduled runs affected.

### Run 1
- **Run ID:** [32615678684](https://github.com/aqlaboratory/openfold-3/actions/runs/32615678684)
- **Time:** 2026-08-23T03:34:11Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 97135888268)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `f9649cce7de32382bc1100e8e9e1de2301adf2c2`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference.`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

### Run 2
- **Run ID:** [32617889227](https://github.com/aqlaboratory/openfold-3/actions/runs/32617889227)
- **Time:** 2026-08-23T04:26:46Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 97141446677)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `f9649cce7de32382bc1100e8e9e1de2301adf2c2`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference.`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

---

## 2026-08-24

**Cause:** Same missing checkpoint error as 2026-08-22 and 2026-08-23 — `openbind-2025-06-30-174k` not found in `/root/.openfold3` on the AMD/ROCm runner. Fourth consecutive day with this identical failure. Two scheduled runs affected. Persistent OF3 CI-infrastructure issue on the AMD runner, not an AWS GPU outage.

### Run 1
- **Run ID:** [32686976308](https://github.com/aqlaboratory/openfold-3/actions/runs/32686976308)
- **Time:** 2026-08-24T03:35:26Z (run_attempt 2)
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 97316237360)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `f9649cce7de32382bc1100e8e9e1de2301adf2c2`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

### Run 2
- **Run ID:** [32690260716](https://github.com/aqlaboratory/openfold-3/actions/runs/32690260716)
- **Time:** 2026-08-24T04:30:19Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 97322529883)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `f9649cce7de32382bc1100e8e9e1de2301adf2c2`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

---

## 2026-08-25

**Cause:** Same missing checkpoint error as 2026-08-22 through 2026-08-24 — `openbind-2025-06-30-174k` not found in `/root/.openfold3` on the AMD/ROCm runner. Fifth consecutive day with this identical failure. One scheduled run observed (only run today; `test-conda` and `test-pixi-cuda` were skipped). Not an AWS GPU outage.

- **Run ID:** [32809003809](https://github.com/aqlaboratory/openfold-3/actions/runs/32809003809)
- **Time:** 2026-08-25T04:27:01Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 97684623800)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `f9649cce7de32382bc1100e8e9e1de2301adf2c2`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

---

## 2026-08-26

**Cause:** Same missing checkpoint error as 2026-08-22 through 2026-08-25 — `openbind-2025-06-30-174k` not found in `/root/.openfold3` on the AMD/ROCm runner. Sixth consecutive day with this identical failure. Two scheduled runs affected. Not an AWS GPU outage.

### Run 1
- **Run ID:** [32927057774](https://github.com/aqlaboratory/openfold-3/actions/runs/32927057774)
- **Time:** 2026-08-26T03:36:05Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 98051979359)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `f9649cce7de32382bc1100e8e9e1de2301adf2c2`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

### Run 2
- **Run ID:** [32930290344](https://github.com/aqlaboratory/openfold-3/actions/runs/32930290344)
- **Time:** 2026-08-26T04:27:26Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 98061091635)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `f9649cce7de32382bc1100e8e9e1de2301adf2c2`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

---

## 2026-08-27

**Cause:** `curl` parameter download failure on the AMD runner — the output destination `/home/jan/.openfold3/` is a directory rather than a file. Tests never ran. Not an AWS GPU outage. The error indicates a CI runner state issue (the path exists as a directory, blocking the download). This is a new failure mode compared to the preceding checkpoint-not-found errors (Aug 22–26).

- **Run ID:** [33045827431](https://github.com/aqlaboratory/openfold-3/actions/runs/33045827431)
- **Run #:** 220
- **Time:** 2026-08-27T06:25:49Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 98429469520)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `042c74f340c18cff6d35ff9dc00c444a335aa5be`
- **Failed Step:** `Download OpenFold parameters` (step 8)
- **Error:** `Warning: Failed to open the file /home/jan/.openfold3/: Is a directory` / `curl: (23) Failure writing output to destination`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`
- **Assessment:** The curl output target path already exists as a directory on the AMD self-hosted runner. This prevents parameter download and causes the integration test step to be skipped entirely. Likely requires manual cleanup of `/home/jan/.openfold3/` on the `omsf-amd-aupcloud` runner.

---

## 2026-09-03

**Cause:** Same checkpoint validation error (`openbind-2025-06-30-174k` not found in `/root/.openfold3`) — now appearing on CUDA runners as well as AMD. Failure on PR branch `claude/pr-393-test-import-error-zac4a1` (PR #394, workflow_dispatch). The scheduled main branch run #236 (2026-09-03T05:22:45Z) **passed**. The AMD job passed in this PR run; three CUDA test jobs failed at the "Run integration test" step. AWS instance provisioning succeeded for all jobs (not an AWS capacity issue).

- **Run ID:** [33714692716](https://github.com/aqlaboratory/openfold-3/actions/runs/33714692716)
- **Run #:** 234
- **Branch:** `claude/pr-393-test-import-error-zac4a1` (PR #394)
- **Event:** workflow_dispatch
- **Time:** 2026-09-03T04:20:40Z – 04:59:25Z
- **Commit:** `8cba31c782c9e5a07271184bc2618f4e8883c825` (Source deepspeed from conda-forge and regenerate the production lock)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]`
- **Error:** `pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig — Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3, cowardly refusing to perform inference. Please run setup_openfold to download the current default parameters or specify a valid checkpoint path with --inference-ckpt-path`

### Failed Jobs

| Job | Job ID | Runner |
|-----|--------|--------|
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | 100521573034 | AWS EC2 (runner-63hpalu7) |
| `test-conda (12.1.1-cudnn8-devel-ubuntu22.04, yaml) / test-openfold-docker` | 100521607984 | AWS EC2 (runner-xxjq2fkq) |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | 100521682476 | AWS EC2 (runner-jmj2u817) |

### Passing Jobs

- `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` — **passed** on `omsf-amd-aupcloud`
- All `start-aws-runner` and `stop-aws-runner` jobs — **passed**

### Assessment

Not an AWS GPU outage. The parameter cache was restored (step 7 succeeded) but did not contain the `openbind-2025-06-30-174k` checkpoint name required by the PR's code. This PR changes the conda environment (deepspeed from PyPI to conda-forge, pytorch 2.5.1→2.10.0), which may have caused a cache miss or served a stale cache lacking the new checkpoint. The same checkpoint name mismatch drove the AMD runner failures from 2026-08-22 through 2026-08-27. The scheduled main run passed on the same day, suggesting the issue is specific to this PR's cache state or environment.

---

## 2026-09-08

**Cause:** External service timeout — ColabFold API (`api.colabfold.com`) connection timed out during the `msa-no_templates-ubiquitin` test. Recurring pattern previously seen on 2026-08-09, 2026-08-11, and 2026-08-12. Not an AWS GPU outage; not an OF3 code bug. Two consecutive scheduled runs affected.

### Run 1
- **Run ID:** [34183685544](https://github.com/aqlaboratory/openfold-3/actions/runs/34183685544)
- **Run #:** 248
- **Time:** 2026-09-08T03:29:28Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 101927687126)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `e47adbf95448956574603c9e8eb703cbb0c3bb0b`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

### Run 2
- **Run ID:** [34187127942](https://github.com/aqlaboratory/openfold-3/actions/runs/34187127942)
- **Run #:** 249
- **Time:** 2026-09-08T04:28:47Z
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 101937614761)
- **Runner:** `omsf-amd-aupcloud` (self-hosted AMD GPU)
- **Commit:** `e47adbf95448956574603c9e8eb703cbb0c3bb0b`
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`
- **Skipped Jobs:** `test-conda`, `test-pixi-cuda`

---

## 2026-09-11

**Cause:** Default checkpoint `openbind-2025-06-30-174k` not found in `/root/.openfold3` on the CUDA EC2 runners. The `actions/cache` restore succeeded (step 7: "Cache download of parameters" — hit) but delivered files to the wrong path. The AMD cache entry was stored with `HOME=/home/jan` (the AMD runner's persistent user); EC2 runners have `HOME=/home/ubuntu`. Because `actions/cache` stores absolute paths (tar -P), the restore unpacked files to `/home/jan/.openfold3` on the EC2 runner — a path not mounted into Docker — while the cache-hit gate skipped the S3 download, leaving `/root/.openfold3` empty. Fixed in PR #404 (`feature/split-parameter-cache-by-runner`); subsequent run #255 passed.

- **Run ID:** [34558633289](https://github.com/aqlaboratory/openfold-3/actions/runs/34558633289)
- **Run #:** 254
- **Branch:** main @ `346c0efe3b4d4f08c3f8c8ad481fe3dc999287cf`
- **Time:** 2026-09-11T03:29:31Z – 04:19:54Z

### Failed / Cancelled Jobs

| Job | Status | Job ID | Runner |
|-----|--------|--------|--------|
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **failure** | 103136993054 | ip-172-31-5-56 (runner-03f3rsj7) |
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | cancelled | 103136966042 | ip-172-31-1-25 (runner-xjaxxdi2) |

### Passing Jobs

- `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` — **passed** (AMD runner uses local disk, not `actions/cache`)

### Failed Test

```
FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[no_msa-no_templates-protein_only]
pydantic_core._pydantic_core.ValidationError: 1 validation error for InferenceExperimentConfig
  Value error, Default checkpoint openbind-2025-06-30-174k not found in /root/.openfold3,
  cowardly refusing to perform inference. Please run `setup_openfold` to download the current
  default parameters or specify a valid checkpoint path with `--inference-ckpt-path`
```

---

## 2026-09-16

**Cause:** External service timeout — RCSB PDB GraphQL API (`data.rcsb.org`) read-timed-out (30s) while `fetch_label_to_author_chain_ids` (`openfold3/core/data/tools/rscb.py`) was remapping ColabFold template chain IDs for 218 PDB entries. A new external-dependency timeout signature for this log — distinct from the recurring `api.colabfold.com` MSA-submission timeouts seen on 2026-08-09, 2026-08-11, 2026-08-12, and 2026-09-08 (this run's log also shows an unrelated, non-fatal `api.colabfold.com` retry warning earlier in the same job, which the code recovered from). Classifies as `code` per this log's rules (pytest FAILED line + exception from library code), same as the ColabFold timeouts, even though the underlying trigger is an external-service flake, not an OF3 logic bug. Not an AWS GPU outage — AWS instance provisioning succeeded for both CUDA legs. Same commit (`6569fcc7edd4afd5f887bf924ae0d2f613977763`) passed 3/3 the previous night (run #264), confirming this is not a regression from a code or workflow change.

- **Run ID:** [35052050368](https://github.com/aqlaboratory/openfold-3/actions/runs/35052050368)
- **Run #:** 266
- **Branch:** main @ `6569fcc7edd4afd5f887bf924ae0d2f613977763`
- **Time:** 2026-09-16T03:30:22Z – 04:03:47Z
- **Failed Job:** `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` (job ID: 104654864474)
- **Failed Test:** `openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]`
- **Error:** `RuntimeError: Failed to fetch chain ID mappings from RCSB for 218 entries. Cannot proceed without chain ID re-mapping.` — chained from `requests.exceptions.ReadTimeout: HTTPSConnectionPool(host='data.rcsb.org', port=443): Read timed out. (read timeout=30)` (`openfold3/core/data/tools/rscb.py:70`, request originates at `rscb.py:60`)

### Cascading cancellation

- `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` (job ID: 104654836117) — **cancelled** (`##[error]The operation was canceled.`) at 2026-09-16T03:50:58Z, ~5 minutes after the cuda12 sibling failed. `test-pixi-cuda`'s `strategy:` block does not set `fail-fast: false`, so GitHub's default matrix fail-fast cancelled this leg mid-test (submitting `test_pocket_constraint_localizes_ligand` to the ColabFold MSA server) once cuda12 failed — not a timeout-minutes cap, not superseded by a newer run, not manual. Same fail-fast mechanism as run #254 (2026-09-11), with the failing/cancelled legs reversed.

### Passing Jobs

- `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` — **passed** (33 min)

---

## 2026-09-17

**Cause:** Same RCSB PDB GraphQL API (`data.rcsb.org`) chain-ID-mapping failure first seen on 2026-09-16 (`fetch_label_to_author_chain_ids` in `openfold3/core/data/tools/rscb.py`), same commit (`6569fcc7edd4afd5f887bf924ae0d2f613977763`), but tonight it hit two of the three tracked jobs directly and took out the third via matrix fail-fast — the first night in this log where all three tracked jobs are simultaneously non-passing. Classifies as `code` per this log's rules (pytest FAILED line + exception from library code), same as 09-16, even though the underlying trigger is an external-service dependency.

- **Run ID:** [35178424759](https://github.com/aqlaboratory/openfold-3/actions/runs/35178424759)
- **Run #:** 268
- **Branch:** main @ `6569fcc7edd4afd5f887bf924ae0d2f613977763`
- **Time:** 2026-09-17T03:30:29Z – 03:53:05Z

### Failed Jobs

| Job | Status | Job ID | Runner |
|-----|--------|--------|--------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **failure** | 105065157600 | omsf-amd-aupcloud |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **failure** | 105065627596 | ip-172-31-4-68 (runner-cuy5rzak) |

### Failed Test (both jobs, identical signature)

```
FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]
RuntimeError: Failed to fetch chain ID mappings from RCSB for 218 entries. Cannot proceed without chain ID re-mapping.
```

(`openfold3/core/data/tools/rscb.py`, same code path as the 09-16 failure.)

### Cascading cancellation

- `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` (job ID: 105065614045) — **cancelled** (`##[error]The operation was canceled.`) at 2026-09-17T03:48:10Z, ~5 minutes after the cuda13 sibling failed at 03:42:48Z. `test-pixi-cuda`'s `strategy:` block does not set `fail-fast: false`, so GitHub's default matrix fail-fast cancelled this leg mid-test (submitting `test_pocket_constraint_localizes_ligand` to the ColabFold MSA server, which had just completed) once cuda13 failed — not a timeout-minutes cap, not superseded by a newer run, not manual. Same fail-fast mechanism as runs #254 (2026-09-11) and #266 (2026-09-16).

### Passing Jobs

None. First night in this log where all three tracked jobs (`test-pixi-amd`, `test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`) are simultaneously non-passing.

---

## 2026-09-19

**Cause:** `api.colabfold.com` MSA-submission read-timeout — the same external-service signature first seen on 2026-09-08, now recurring after a six-night gap (09-09 through 09-18 all showed a different or no failure signature). First nightly run on `7de748b7bc93adb5af0a4032d5e9f208b6e1325f` (PR #417 `feature/rcsb-template-call-fix`, merged 2026-09-18T08:09:10Z — validated clean via `workflow_dispatch` run #272 the night before). The RCSB template-fetch code path touched by PR #417 was not implicated in tonight's failure; the exception originates from ColabFold MSA submission (`openfold3/core/data/tools/colabfold_msa_server.py`), an unrelated code path. Classifies as `code` per this log's rules (pytest FAILED line + exception from library code), even though the underlying trigger is an external ColabFold API outage/flake, not an OF3 regression.

- **Run ID:** [35418661454](https://github.com/aqlaboratory/openfold-3/actions/runs/35418661454)
- **Run #:** 273
- **Branch:** main @ `7de748b7bc93adb5af0a4032d5e9f208b6e1325f`
- **Time:** 2026-09-19T03:29:00Z – 03:55:44Z

### Failed Jobs

| Job | Status | Job ID | Runner |
|-----|--------|--------|--------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **failure** | 105832086384 | omsf-amd-aupcloud |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **failure** | 105832419584 | ip-172-31 (AWS) |

### Failed Test (both jobs, identical signature)

```
FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin]
requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.
```

Both jobs show 6 retries against the ColabFold server, each read-timing-out, before pytest recorded the failure (`openfold3/core/data/tools/colabfold_msa_server.py:279`/`283`, raised from `download()` at `colabfold_msa_server.py:269`).

### Cascading cancellation

- `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` (job ID: 105832422791) — **cancelled** (`##[error]The operation was canceled.`) at 2026-09-19T03:50:34Z, ~5 minutes after the cuda13 sibling failed at 03:45:13Z, and only 19 of the 60 allotted `timeout-minutes` elapsed. `test-pixi-cuda`'s `strategy:` block does not set `fail-fast: false`, so GitHub's default matrix fail-fast cancelled this leg mid-test (submitting `test_inference_writes_outputs[msa-templates-ubiquitin]` to the ColabFold MSA server) once cuda13 failed — not a timeout-minutes cap, not superseded by a newer run (no other run in this concurrency group tonight), not manual. Same fail-fast mechanism as runs #254 (09-11), #266 (09-16), and #268 (09-17).

### Passing Jobs

None. Second night in this log (after 09-17) where all three tracked jobs are simultaneously non-passing.

---

## 2026-10-05

**Cause:** `unclassified (log unavailable)` for all three tracked jobs — third night in this log (after 09-17 and 09-19) where all three are simultaneously non-passing, and the first where the classification itself could not be completed. All three legs' setup steps (checkout, GHCR login, Docker Buildx, build-and-push test image, `start-aws-runner`, parameter cache) succeeded; each failed specifically at the "Run integration test" step. That shared failure point is suggestive of a common cause, but it could not be confirmed against any of this log's signatures (`aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, `code`) because the job logs could not be fetched this session.

**Why the logs were unavailable:** every attempt to fetch the job logs — `gh api repos/aqlaboratory/openfold-3/actions/jobs/<id>/logs`, `gh run view --log`, and a direct `curl` on the Azure Blob Storage redirect target returned by the GitHub API — returned `403 Forbidden`. This session's egress-proxy status endpoint (`http://127.0.0.1:40399/__agentproxy/status`) confirms these are organization network-policy denials at the CONNECT level (`"connect_rejected"`, `"gateway answered 403 to CONNECT (policy denial or upstream failure)"`), not a GitHub-side error or an expired SAS signature:

```
"recentRelayFailures": [
  {"kind": "connect_rejected", "detail": "gateway answered 403 to CONNECT (policy denial or upstream failure)", "host": "productionresultssa1.blob.core.windows.net:443"},
  {"kind": "connect_rejected", "detail": "gateway answered 403 to CONNECT (policy denial or upstream failure)", "host": "results-receiver.actions.githubusercontent.com:443"}
]
```

Both hosts are where GitHub Actions redirects log downloads. Per this session's operating rules, a policy denial (403/407) at the proxy is not to be retried or routed around, so no further log-fetch attempts were made and this is recorded as `unclassified (log unavailable)` per this log's explicit fallback rule, rather than guessed at from the job metadata alone. **Flagged for human follow-up on two fronts:** (1) the underlying test failure itself, and (2) whether this network path needs to be allow-listed for this scanning session/environment so future nightly scans can classify failures again.

- **Run ID:** [37260402169](https://github.com/aqlaboratory/openfold-3/actions/runs/37260402169)
- **Run #:** 307
- **Branch:** main @ `1d48c84` (unchanged for 3 nights since run #303/10-03)
- **Time:** 2026-10-05T03:40:57Z – 04:04:37Z

### Failed Jobs

| Job | Status | Job ID | Failed step | Step window |
|-----|--------|--------|-------------|-------------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **failure** | 111606231484 | Run integration test | 03:41:17 – 03:52:51 |
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | **failure** | 111606858956 | Run integration test | 03:45:11 – 04:04:28 |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **failure** | 111606857931 | Run integration test | 03:45:01 – 04:04:33 |

### Failed Test

Log line unavailable — see "Why the logs were unavailable" above. No pytest output, assertion, or exception could be read for any of the three jobs this session.

### Passing Jobs

None. Third night in this log (after 09-17 and 09-19) where all three tracked jobs are simultaneously non-passing.

---

## 2026-10-06

**Cause:** `unclassified` for both CUDA legs — each hit the job-level `timeout-minutes: 60` cap mid-suite rather than failing on an assertion or exception, and neither matches this log's `msa-hang` signature closely enough to classify as such (see detail below). The AMD leg passed.

- **Run ID:** [37409527801](https://github.com/aqlaboratory/openfold-3/actions/runs/37409527801)
- **Run #:** 309 (primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `939ebd4b2b5e26f0b2e97cfc22291853f6be05a0` (PR #436 "Start --num_model_seeds from the configured seed instead of a fixed 42", merged since run #307–308/10-05)
- **Time:** 2026-10-06T03:33:20Z – 04:42:19Z

### Cancelled Jobs

| Job | Status | Job ID | Cancelled step | Step window | Job wall time |
|-----|--------|--------|-----------------|-------------|---------------|
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | **cancelled** | 112095075518 | Run integration test | 03:40:07 – 04:35:32 | 60m28s (03:35:17–04:35:45) |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **cancelled** | 112095193667 | Run integration test | 03:39:41 – 04:36:01 | 60m29s (03:35:46–04:36:15) |

Both job wall times match the `timeout-minutes: 60` cap set on `test-openfold-docker-pixi` in `ci-integration-test-pixi-cuda-reusable.yml` — this is a cap cancellation, not a fail-fast cascade (no sibling failure occurred to trigger one; `test-pixi-cuda`'s `strategy:` has no `fail-fast: false` but nothing failed) and not superseded by a newer run (each leg is the only run in its `${{ github.workflow }}-pixi-cuda-...-${{ matrix.pixi_env }}` concurrency group tonight).

### Classification detail (why neither is `msa-hang`)

This log's `msa-hang` signature requires the last pytest line to be a `test_inference_writes_outputs[msa-...]` case with no `PASSED`/`FAILED` after it, or a literal `TimeoutError: MSA server` string. Neither job's log matches:

- **cuda12** — last line before `##[error]The operation was canceled.` (04:35:32.8795952Z):
  ```
  openfold3/tests/inference/test_templates.py::test_template_lowers_rmsd[1y57]
  ```
  This is `test_template_lowers_rmsd`, not `test_inference_writes_outputs[msa-...]`, and no `TimeoutError: MSA server` string appears anywhere in the log.

- **cuda13** — last line before `##[error]The operation was canceled.` (04:36:01.9591332Z) is simply:
  ```
  PASSED
  ```
  (timestamped 04:32:37.4853688Z, for the previous test) followed by **no further output at all** for ~3m24s until the cancellation. No next-test node ID was ever printed — in every other test transition in both jobs' logs, the next node ID appears within single-digit seconds of the prior `PASSED`. This gap is anomalous and worth a human look, but it doesn't contain either literal signature string, so it is not binned as `msa-hang` on a guess.

Both are therefore recorded `unclassified` per this log's rule ("none of the above — flag as needing a human").

**Context, not cause:** earlier in the cuda12 job, a different (passing) test — `test_pocket_constraint_localizes_ligand`, which does call the ColabFold MSA server — spent ~10m44s rate-limited (`Sleeping for Ns. Reason: RATELIMIT`, ~80 occurrences, 03:21:18Z–03:32:01Z) before completing and passing. That test did not fail, but it shows the 60-minute per-job budget has little slack on nights when ColabFold responds slowly, which may be a contributing factor to why the suite ran out of time rather than evidence of a specific hang.

### Passing Jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 112094591348 | 47 min |

---

## 2026-10-07

**Cause:** `code` — `test_cuda_allocator.py::test_matches_snapshot` failed on both CUDA legs with `AssertionError: Values are not sufficiently close.` Both legs' logs carry the identical `UserWarning` (`openfold3/tests/conftest.py:261`) already seen on 2026-09-25/26 (run #288, off-schedule): `Snapshot environment mismatch in nvidia/: torch_version: stored=2.12.1, current=2.10.0, gpu_name: stored=NVIDIA GB10, current=NVIDIA A10G` — the stored allocator snapshot was captured on different hardware/torch version than the CI runner. Not an AWS GPU outage: `start-aws-runner` succeeded on both legs; the failure is isolated to pytest inside the "Run integration test" step. **New context this time:** main advanced from `939ebd4` (run #309/10-06) to `332d3a1`, carrying PR #414, "Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` by default" (merged 2026-10-06T12:23:40Z) — a direct change to CUDA allocator behavior, the exact subsystem this snapshot test exercises. Classified `code` per this log's rules (pytest FAILED line + exception from test/library code), but flagged for a human to confirm whether PR #414 changed the allocator's actual byte-count behavior (a real regression) versus this being the same pre-existing stored-snapshot staleness as run #288 coincidentally recurring now that the test finally ran on CUDA again. First time `test_matches_snapshot` has failed on the regular nightly schedule (previously only seen on the off-schedule run #288).

- **Run ID:** [37567531088](https://github.com/aqlaboratory/openfold-3/actions/runs/37567531088)
- **Run #:** 311
- **Branch:** main @ `332d3a1` (PR #414, merged 2026-10-06T12:23:40Z)
- **Time:** 2026-10-07T03:36:27Z – 04:18:52Z

### Failed Jobs

| Job | Status | Job ID | Failed step | Duration |
|-----|--------|--------|--------------|----------|
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | **failure** | 112619031745 | Run integration test | 23 min (03:38:25–04:01:43) |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **failure** | 112619056940 | Run integration test | 22 min (03:38:31–04:00:15) |

### Failed Test (both jobs, identical signature)

```
FAILED openfold3/tests/test_cuda_allocator.py::test_matches_snapshot - AssertionError: Values are not sufficiently close.
```

```
openfold3/tests/test_cuda_allocator.py::test_matches_snapshot
  /opt/openfold3/openfold3/tests/conftest.py:261: UserWarning: Snapshot environment mismatch in nvidia/:
    torch_version: stored=2.12.1, current=2.10.0
    gpu_name: stored=NVIDIA GB10, current=NVIDIA A10G
  Snapshot tests may fail. Regenerate with: pytest --force-regen
```

### Passing Jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 112618559356 | 42 min |

---

## 2026-10-20

**Cause:** `unclassified` — both Brev legs failed at `start-brev-runner` / "Create Brev runner" because Brev's own CLI rejected the requested instance type: `Skipping: instance type "g5.4xlarge" is not a recognized type; run 'brev search' to see available types`. Not a capacity-exhaustion message (no `InsufficientInstanceCapacity`), not an AWS issue (both AWS `test-pixi-cuda` legs on the same run provisioned via `start-aws-runner` and passed normally), not GPU-busy, and not a runner going offline mid-queue — doesn't match any of this log's six defined signatures (`aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, `code`). First non-pass for either Brev leg since their introduction 2026-10-14 (run #326), breaking a 6-night clean streak. The failure is in Brev's own instance-type catalog/provisioning, not in OF3 code or the test suite — `test-openfold-docker-pixi` never ran on either leg (both `skipped`, cascading from the `start-brev-runner` failure).

- **Run ID:** [39364702695](https://github.com/aqlaboratory/openfold-3/actions/runs/39364702695) (run #338, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `7bebb7ac676d9ceb1510ac87d99f9803abf01f19` (PR #459, merged since run #336/337's `0d25195`)
- **Time:** 2026-10-20T03:31:03Z – 03:31:33Z (both Brev legs failed within ~15–20s of starting)

### Failed Jobs

| Job | Status | Job ID | Failed step |
|-----|--------|--------|--------------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | **failure** | 118438752342 | Create Brev runner |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | **failure** | 118438752477 | Create Brev runner |

### Error (both legs, identical signature)

```
Attempting to create 1 instance(s) with 1 parallel attempts
Instance types to try: g5.4xlarge

Trying g5.4xlarge for 1 instance(s)...
Skipping: instance type "g5.4xlarge" is not a recognized type; run 'brev search' to see available types

Type g5.4xlarge had failures, trying next type...

Warning: Only created 0/1 instances
could only create 0/1 instances
subprocess.CalledProcessError: Command '['brev', 'create', '<runner-id>', '--type', 'g5.4xlarge', '--startup-script', '@/tmp/<tmpfile>.sh', '--timeout', '900', '--jupyter=false']' returned non-zero exit status 1.
```

(`start-brev-runner` input `brev_instance_type: g5.4xlarge`, same value used successfully every prior night since 10-14 — this appears to be a change on Brev's side, not a workflow-config regression that just happened to surface tonight.)

### Cascading skip

- `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` (job ID: 118438852796) — **skipped**, no runner available
- `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` (job ID: 118438894773) — **skipped**, no runner available

### Passing Jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 118439677412 | 40 min |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 118439697678 | 36 min |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 118438752790 | 52 min |

### Assessment

**Flagged for a human:** confirm whether Brev deprecated or renamed the `g5.4xlarge` SKU under the `OMSF-Brev` org (`brev search` would list current types) and update the `brev_instance_type` input in `.github/workflows/ci-integration-test-pixi-cuda-brev-reusable.yml` to match. Until fixed, both Brev legs will fail every night regardless of code changes on `main` — this is an infrastructure/config issue, not a regression to bisect. Also relevant to the pending two-week Brev-vs-AWS pass-rate comparison (due 2026-10-28, per the monitoring brief): this failure should be weighed as a Brev-catalog/config issue rather than counted at face value against Brev's underlying reliability when that report is written.

---

## 2026-10-21

**Cause:** Two unrelated non-passes the same night, first time this log has recorded all five tracked jobs non-passing simultaneously. (1) `code` — recurring `api.colabfold.com` MSA-submission read-timeout (same signature as 08-09, 08-11, 08-12, 09-08, and 09-19) hit all three non-Brev tracked jobs. (2) `unclassified` — both Brev legs failed a second consecutive night at `start-brev-runner` with the same "`g5.4xlarge` is not a recognized type" error first seen 10-20 (run #338), still unresolved.

- **Run ID:** [39539067117](https://github.com/aqlaboratory/openfold-3/actions/runs/39539067117)
- **Run #:** 340 (primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `b2b9f932c050f22568dcb843ef388f1dd8aceec9` (PR #467, dependabot bump of `prefix-dev/setup-pixi` 0.11.0→0.11.2, merged since run #338/339's `7bebb7a`)
- **Time:** 2026-10-21T03:31:44Z – 04:00:55Z

### ColabFold timeout (`code`) — all three non-Brev legs, identical signature

| Job | Job ID | Failed step | Duration |
|-----|--------|--------------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 119022380282 | Run integration test | 14 min (03:37:06–03:46:05) |
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | 119023227800 | Run integration test | 20 min (03:34:38–03:55:04) |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | 119023278489 | Run integration test | 16 min (03:34:49–03:50:51) |

```
FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.
```

All three jobs show 6 retries against the ColabFold server (`openfold3/core/data/tools/colabfold_msa_server.py:279`/`283`, raised from `download()` at `colabfold_msa_server.py:269`), each read-timing-out, before pytest recorded the failure — identical to the pattern on 09-19. Both AWS CUDA legs' `start-aws-runner` and all four CUDA/Brev legs' parameter-cache steps succeeded; the failure is isolated to the ColabFold network call inside "Run integration test."

### Brev instance-type rejection (`unclassified`) — both Brev legs, second consecutive night

| Job | Job ID | Failed step |
|-----|--------|--------------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 119022380639 | Create Brev runner |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 119022380796 | Create Brev runner |

```
Trying g5.4xlarge for 1 instance(s)...
Skipping: instance type "g5.4xlarge" is not a recognized type; run 'brev search' to see available types

Type g5.4xlarge had failures, trying next type...

Warning: Only created 0/1 instances
could only create 0/1 instances
subprocess.CalledProcessError: Command '['brev', 'create', 'runner-t8pcglck', '--type', 'g5.4xlarge', '--startup-script', '@/tmp/tmpwony48s8.sh', '--timeout', '900', '--jupyter=false']' returned non-zero exit status 1.
```

Identical signature to run #338 (10-20) — the `brev_instance_type: g5.4xlarge` input in `.github/workflows/ci-integration-test-pixi-cuda-brev-reusable.yml` is still rejected by Brev's own CLI, two nights running. Cascading `test-openfold-docker-pixi` skip on both legs (no runner provisioned, jobs never expanded).

### Cascading skip

- `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` (job ID: 119022486605) — **skipped**, no runner available
- `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` (job ID: 119022513755) — **skipped**, no runner available

### Passing Jobs

None. First night in this log where all five tracked jobs (three non-Brev + two Brev) are simultaneously non-passing.

### Assessment

**Still flagged for a human:** the Brev `g5.4xlarge` catalog issue has not been fixed since yesterday's entry — confirm the correct instance-type SKU via `brev search` against the `OMSF-Brev` org and update the workflow input. The ColabFold timeout is an external-service flake per this log's established pattern, not expected to need a code change; recommend watching the next clean night to confirm, same as every prior ColabFold-timeout entry.

---

## 2026-10-22

**Cause:** Three unrelated non-passes the same night. (1) `code` — recurring `api.colabfold.com` MSA-submission read-timeout (same signature as 09-19, 10-21, and others) hit `test-pixi-cuda (openfold3-cuda13)` and `test-pixi-amd (openfold3-rocm7)`, on two different tests. (2) matrix fail-fast — `test-pixi-cuda (openfold3-cuda12)` was cancelled when its cuda13 sibling failed. (3) `unclassified` — `test-pixi-cuda-brev (openfold3-cuda12)` ran to its 60-minute job timeout and was killed, with a suspicious silent gap before cancellation that does not quite match this log's `msa-hang` signature. Both Brev legs provisioned a runner successfully tonight for the first time since 10-19 — PR #469 (today's head commit) added `g6.4xlarge` as a fallback instance type, which appears to have resolved the 10-20/10-21 "`g5.4xlarge` is not a recognized type" rejection.

- **Run ID:** [39717308935](https://github.com/aqlaboratory/openfold-3/actions/runs/39717308935)
- **Run #:** 342 (primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `e242b404e0a4c811a4bbe5b29a0ab39a2f3edb82` (PR #469, "adds g6.4xlarge to allowed instance types for brev integration tests", merged since run #340/341's `b2b9f93`)
- **Time:** 2026-10-22T03:31:30Z – 04:45:08Z

### ColabFold timeout (`code`) — two legs, two different tests, same server signature

| Job | Job ID | Failed step | Duration |
|-----|--------|--------------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 119622406560 | Run integration test | 23 min (03:31:49–03:54:21) |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | 119623170212 | Run integration test | 33 min (03:38:12–04:06:53) |

```
FAILED openfold3/tests/inference/test_pocket_constraints.py::test_pocket_constraint_localizes_ligand - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.
FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.
```

Both failures are `requests.exceptions.ConnectionError` read-timeouts against `api.colabfold.com`, same host and error class as every prior ColabFold entry in this log (08-09, 08-11, 08-12, 09-08, 09-19, 10-21), but on two different tests this time (`test_pocket_constraint_localizes_ligand` on AMD vs. `test_inference_writes_outputs[msa-no_templates-ubiquitin]` on cuda13) — consistent with a broader ColabFold-side degradation tonight rather than one specific query being slow.

### Matrix fail-fast cancellation — `test-pixi-cuda (openfold3-cuda12)`

| Job | Job ID | Cancelled step | Duration |
|-----|--------|--------------|----------|
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | 119623131888 | Run integration test | 41 min (03:39:19–04:14:11) |

```
openfold3/tests/test_cuda_allocator.py::test_matches_snapshot PASSED
##[error]The operation was canceled.
```

`test-pixi-cuda`'s `strategy:` block (`.github/workflows/integration-test.yml`) carries no `fail-fast: false` override, so GitHub's default matrix fail-fast cancelled this leg once its cuda13 sibling failed (above) at 04:07:05Z — cancellation landed here at 04:14:11Z, ~7 minutes later, consistent with this log's historical fail-fast propagation delay (runs #268, #273). Not a timeout-minutes cap (only 41 of 60 minutes elapsed) and not superseded by a newer run (`list_workflow_runs` shows no other `workflow_dispatch`/`main` run in this concurrency group tonight).

### Timeout-cap cancellation, near-miss on `msa-hang` (`unclassified`) — `test-pixi-cuda-brev (openfold3-cuda12)`

| Job | Job ID | Cancelled step | Duration |
|-----|--------|--------------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | 119624255440 | Run integration test | 60 min (03:58:48–04:37:59) |

```
openfold3/tests/test_cuda_allocator.py::test_matches_snapshot PASSED
##[error]The operation was canceled.
```

(identical last pytest line to the fail-fast case above, but on this job the gap before cancellation is ~8 minutes — 04:29:56Z to 04:37:59Z — and the job's total runtime (60m23s) exceeds `timeout-minutes: 60`, i.e. GitHub's own cap killed it, not fail-fast.) This log's `msa-hang` signature requires the last pytest line to be a hanging `test_inference_writes_outputs[msa-...]` nodeid, or a `TimeoutError: MSA server` line. Neither appears: the last printed nodeid is the same completed `test_cuda_allocator.py::test_matches_snapshot`, and whatever test ran next (if any did) never printed its own nodeid before the cap fired — pytest's `-vvv` normally flushes a test's nodeid immediately on start (confirmed from the same log's earlier lines), so its total absence here is itself unusual. Recording `unclassified` per this log's "don't guess" rule. **Flagged for a human:** check `openfold3/tests/test_cuda_allocator.py`'s position in the collected test order relative to `openfold3/tests/inference/test_inference_full.py` (MSA-dependent) to confirm whether an MSA-server call was in fact in flight when the cap hit.

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 119624327964 | 59 min |

### Assessment

The ColabFold timeouts are an external-service flake per this log's established pattern (08-09 through 10-21) — no code change expected; watch for the next clean night. The cuda12 AWS cancellation is fully explained by matrix fail-fast and needs no action. **Still flagged for a human:** the `test-pixi-cuda-brev (openfold3-cuda12)` cap-kill, which doesn't cleanly fit any defined signature — worth a second look once the next Brev `msa-hang`-shaped cancellation (if any) gives more log detail to compare against. Separately, good news: PR #469's `g6.4xlarge` fallback appears to have fixed the two-night Brev `g5.4xlarge` catalog rejection (10-20, 10-21) — both Brev legs provisioned a runner cleanly tonight.

---

---

## 2026-10-24

**Cause:** One non-pass class, one leg. `test-pixi-cuda (openfold3-cuda13)`'s own `start-aws-runner` succeeded (launched an instance in `us-east-2` on the second AZ retry), but the leg was cancelled by matrix fail-fast once its cuda12 sibling hit `aws-capacity` (full detail in `aws-outage-failures.md`) — the downstream `test-openfold-docker-pixi` step never started. Recorded here, not in `aws-outage-failures.md`, because the aws-capacity signature itself belongs to cuda12 only; cuda13's own non-pass is the fail-fast cascade, consistent with this log's established split (09-16, 09-17, 09-19, 10-22).

- **Run ID:** [40058531049](https://github.com/aqlaboratory/openfold-3/actions/runs/40058531049)
- **Run #:** 347 (primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `a83cb119f58a86306f9d66ca528ef2a0fffad250` (unchanged since run #345/346's `a83cb11`, 10-23)
- **Time:** 2026-10-24T03:29:51Z – 03:38:44Z

### Matrix fail-fast cancellation — `test-pixi-cuda (openfold3-cuda13)`

| Job | Job ID | Cancelled step | Duration |
|-----|--------|--------------|----------|
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | 120767336406 | (never started — cancelled at dispatch) | 0 min (03:32:25–03:32:25) |

```
Launched in us-east-2
##[error]The operation was canceled.
```

`test-pixi-cuda`'s `strategy:` block (`.github/workflows/integration-test.yml`) carries no `fail-fast: false` override, so GitHub's default matrix fail-fast cancelled this leg's downstream test job the moment its cuda12 sibling's `start-aws-runner` failed at 03:31:45Z. Unlike every prior fail-fast cancellation in this log (runs #254, #266, #268, #273, #279, #340, #342 — all of which were cancelled mid-test, 5–7 minutes after the sibling's failure, or taken out before a runner was even provisioned), this is the first case where the cancelled leg's own infrastructure step (`start-aws-runner`) had already fully succeeded — `runner-o095hzqq` launched in `us-east-2` and the step reported `Launched in us-east-2` with every step conclusion `success` — before the job's overall `conclusion` still came back `cancelled` and the test step was killed before it could start. Not a timeout-minutes cap (the leg ran only ~2.5 minutes), not superseded by a newer run (no other run in this concurrency group tonight), not manual. The corresponding `stop-aws-runner` for this leg ran and succeeded normally (120767335401), tearing down the instance that had just been provisioned for a test that never ran.

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 120768228526 | 37 min |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 120768202969 | 34 min |

### Assessment

The fail-fast cancellation needs no code-side action — it's a direct consequence of cuda12's `aws-capacity` outage (see `aws-outage-failures.md`), and cuda13 would almost certainly have passed (its own runner had already launched cleanly). Both Brev legs passed clean on the unchanged commit, unaffected by the AWS capacity pool exhaustion. The AMD runner situation (now 2 consecutive dark nights, `test-pixi-amd (openfold3-rocm7)` queued since 2026-10-23T03:31:52Z with no runner ever picking it up) is tracked in `aws-outage-failures.md`'s `runner-offline` section, not here, but is the most urgent open item from tonight's scan.

---

## 2026-10-27

**Cause:** `unclassified` — `test-pixi-amd (openfold3-rocm7)` was cancelled by the secondary nightly slot's concurrency group, not by any of this log's seven defined signatures (`aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, `code`). Both AWS `test-pixi-cuda` legs and both Brev `test-pixi-cuda-brev` legs passed clean — this is the only non-pass tonight.

- **Run ID:** [40444773458](https://github.com/aqlaboratory/openfold-3/actions/runs/40444773458) (run #353, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `244136c8f3a281c0a157ac5112e2120437da2b17` (PR #346 "test: add msa_mask/padding tests for create_msa_feature_precursor_of3", new since run #351/10-26's `f87904d`)
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 121993316747)
- **Time:** 2026-10-27T03:32:56Z – 04:33:29Z (cancelled at 04:33:17Z)

### Cancellation detail

```
openfold3/tests/test_of3_model.py::TestOF3Model::test_shape_large_eval[dtype=torch.float32]  ... PASSED
Using default model settings for of3_all_atom
##[error]The operation was canceled.
```

The `Run integration test` step started at 03:45:24Z and was cancelled at 04:33:17Z — 47m53s elapsed, well under the reusable workflow's `timeout-minutes: 60` cap (`.github/workflows/ci-integration-test-pixi-amd-reusable.yml:30`), so this is **not** a timeout-cap cancellation. The last completed test, `test_shape_large_eval[dtype=torch.float32]`, had `PASSED` 1m23s before the cancellation, and the next test (`of3_all_atom`) had only just logged its setup line — no `test_inference_writes_outputs[msa-...]` node ID and no `TimeoutError: MSA server` string anywhere near the cut, so this does not match this log's `msa-hang` signature either. Not manual (no human action in this window).

The cancellation lands **~3 minutes after** tonight's secondary-slot run (#354, [40450085233](https://github.com/aqlaboratory/openfold-3/actions/runs/40450085233), created 2026-10-27T04:30:14Z) opened its own `test-pixi-amd` job entry — which `created_at`/`completed_at` both read 2026-10-27T04:30:1[45]Z, i.e. it was itself immediately skipped by the `if:` guard (`vars.RUN_NIGHTLY`/`NIGHTLY_CRON`, same guard documented throughout `daily-status.md`). Both jobs share the identical concurrency group `${{ github.workflow }}-pixi-amd-${{ github.head_ref || github.ref }}-openfold3-rocm7` with `cancel-in-progress: true` (`.github/workflows/integration-test.yml`). This is the same mechanism already documented in this log for 10-23/10-24 (where the secondary slot's job entry cancelled a *queued, never-started* AMD job the instant it was created) — but this is the **first occurrence where the mechanism cancelled a job that was actively mid-test**, 48 minutes into an apparently-healthy run, rather than one sitting idle in the queue. GitHub Actions evaluates a job's concurrency group before evaluating its own `if:` condition, so a job that will itself be skipped can still cancel an unrelated in-progress job sharing its group — a workflow-design side effect of the two-cron-schedule setup (`17 3 * * *` for this repo, `17 4 * * *` for others, both registered on every job per the top-of-file comment), not a code or infrastructure fault.

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 121994143960 | 52 min |
| `test-pixi-cuda (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 121994077991 | 46 min |
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 121995191817 | 52 min |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 121995260074 | 45 min |

### Assessment

No code regression indicated — the AMD suite was healthy (every visible test `PASSED`) right up to the cancellation, and the cause is fully explained by the concurrency-group/`if:`-guard interaction. **Flagged for a human:** consider scoping `test-pixi-amd`'s (and the other jobs') concurrency `group:` key to exclude the always-skipped secondary cron slot (e.g. keying on `github.event.schedule` too, or dropping the registration of the non-matching cron entirely on jobs gated by the per-repo `if:` guard), since this mechanism has now disrupted AMD coverage twice in a row in two different ways (a stale queued job on 10-23/10-24, an actively-running job tonight) and will keep doing so every night the primary job's runtime happens to straddle 04:30 UTC.

---

## 2026-10-28

**Cause:** `unclassified (log unavailable)` × 3 — tonight's scan could not fetch any job log. Every `actions/jobs/<id>/logs` call 302-redirects to `productionresultssa0.blob.core.windows.net`, and this session's egress proxy rejected the `CONNECT` tunnel to that host with `403` (policy denial, confirmed three times via `/__agentproxy/status`'s `recentRelayFailures` — not an expired-URL or 404 case). Per this log's/`daily-status.md`'s explicit rule, every non-pass tonight is recorded `unclassified (log unavailable)` rather than guessed from the job conclusion. This includes the two AWS `start-aws-runner` failures, which on every prior occurrence of this exact shape (runs #252, #282, #284, #291, #295, #299, #314, #316, #345, #347, #351) turned out to be `aws-capacity` — tonight's could be the same, or could be something else; it cannot be confirmed, so (per this file's/`aws-outage-failures.md`'s split) they are **not** filed under `aws-outage-failures.md` and instead sit here, flagged for re-classification once log access works again.

- **Run ID:** [40626451630](https://github.com/aqlaboratory/openfold-3/actions/runs/40626451630) (run #355, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `ddcaaa99c31917d5370dfa41d9431bce13664a56` (PR #489 "Pin ruff version", new since run #353/10-27's `244136c8`)

### Failed jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda (openfold3-cuda12) / start-aws-runner` | 122612406771 | 03:24:00–03:25:45 (1m45s) | log unavailable — cannot confirm `aws-capacity` tonight |
| `test-pixi-cuda (openfold3-cuda13) / start-aws-runner` | 122612406669 | 03:24:00–03:25:43 (1m43s) | log unavailable — same shape as cuda12 |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 122612406772 | 03:23:59–03:24:06 (7s) | log unavailable — 7s runtime is far too short for the suite to have started; looks like an early-stage failure (image pull / runner registration), not a `code` failure, but unconfirmed |

Cascading/incidental, not separately classified: both `test-pixi-cuda` legs' `stop-aws-runner` steps also failed (jobs 122612956565, 122612967995) — consistent with every prior `aws-capacity` night's cascading `StopAWS.__init__()` `TypeError` (no instance was ever created to tear down), but unconfirmed tonight for the same log-access reason. `test-pixi-cuda-brev (openfold3-cuda13)`'s cleanup `stop-brev-runner` step (job 122626868292, 04:11:41–04:22:09) also failed — this one is new (no precedent in this log) and does not affect that leg's `test-openfold-docker-pixi` PASSED result, but is worth a human's eye once logs are reachable in case it left a Brev instance running.

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | — | 48 min |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | — | 42 min |

### Assessment

No log-based classification possible tonight — this is purely an access limitation in this execution environment (egress proxy policy blocks `*.blob.core.windows.net`, where GitHub now redirects `actions/jobs/<id>/logs` and `actions/runs/<id>/logs`), not a statement about the underlying failures. **Flagged for a human:** pull the three failed jobs' raw logs directly from the Actions UI (or a session/proxy without this block) to retro-classify them, especially the two AWS legs — if they're `aws-capacity` as their shape suggests, they belong in `aws-outage-failures.md` instead. Both Brev legs passed clean on tonight's commit (a lint-tooling-only change), unaffected by whichever of AWS/AMD/log-access issue is behind the other three.

---

## 2026-10-29

**Cause:** `unclassified` — `test-pixi-amd (openfold3-rocm7)` failed in its `Run actions/checkout@v7` step, 8 seconds into the job, before any test or build step ran. Matches none of this log's seven defined signatures (`aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, `code`). First night under the new three-job scope — PR #493 removed the AWS `test-pixi-cuda` job entirely (see `daily-status.md`'s 2026-10-29 scope-change note); both `test-pixi-cuda-brev` legs passed clean.

- **Run ID:** [40811962445](https://github.com/aqlaboratory/openfold-3/actions/runs/40811962445) (run #357, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `fb656973bc96a8de210e49d14000563fc4fc51a9` (on top of PR #493 "Remove aws GPU workflows" and PR #490 "refactor(templates): make the preprocessing worker pool configurable", new since run #355/10-28's `ddcaaa99`)
- **Failed Job:** `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` (job ID: 123244115160), runner `omsf-amd-aupcloud`
- **Time:** 2026-10-29T03:24:30Z – 03:24:38Z (8s)

### Failure detail

```
Syncing repository: aqlaboratory/openfold-3
Working directory is '/home/jan/actions-runner/_work/openfold-3/openfold-3'
Adding repository directory to the temporary git global config as a safe directory
Deleting the contents of '/home/jan/actions-runner/_work/openfold-3/openfold-3'
##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'
```

`actions/checkout@v7`'s `clean: true` step tried to delete the existing workspace contents before re-cloning and hit a permission-denied error on a single leftover file, `.pytest_cache/.gitignore`, owned by a UID the Actions runner user (`jan`) cannot unlink — most likely written by a previous test run's Docker container running as a different (possibly root/container-internal) UID against the bind-mounted workspace. Checkout never completed, so no build, no image pull of substance, and no pytest ran at all. The subsequent "Reclaim workspace ownership" step (`docker run ... --entrypoint chown ...`) also failed, but as an unrelated secondary effect: it tried to `docker run` the test image tag before that tag had ever been pushed (`Build and push test image` is a later, skipped step), so it failed with `unauthorized` pulling a nonexistent manifest — not itself diagnostic of the real cause.

This is a self-hosted-runner workspace/permissions issue, not an OF3 code defect, an AWS/Brev infra outage, or any of this log's other six defined signatures, so it is recorded `unclassified` per this log's rule rather than guessed into one of them.

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 123246131966 | 50 min |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 123246071185 | 43 min |

### Assessment

No code regression indicated — both Brev legs passed clean on tonight's commit, and the AMD failure never reached any test code. **Flagged for a human:** the self-hosted AMD runner (`omsf-amd-aupcloud`) has a workspace file (`.pytest_cache/.gitignore`) that the runner's own user can't delete, which will block every future `test-pixi-amd` run on this runner until it's cleared manually (e.g. `sudo rm -rf` on the runner host, or fixing whatever container UID mapping wrote the file in the first place) or `actions/checkout`'s `clean` behavior is changed to tolerate it.

---

## 2026-10-30

**Cause:** `unclassified` × 2 — two unrelated non-passes tonight, neither matching this log's seven defined signatures.

- **Run ID:** [40997176233](https://github.com/aqlaboratory/openfold-3/actions/runs/40997176233) (run #359, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `ac128070c79cbd48b2cb7dbbdcc81be7233ff51f` (merge PR #486 "fix: don't reassign used ground-truth copies in greedy permutation", on top of PR #498 "ci: run the test image by digest, not by a shared tag", PR #495 and PR #476, new since run #357/10-29's `fb656973`)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | 123874699790 | 03:30:11–04:30:30 (60m19s) | **CANCELLED** at the 60-min `timeout-minutes` cap. Last pytest line before cancellation: `openfold3/tests/inference/test_templates.py::test_template_lowers_rmsd[1y57]` collected/started, no `PASSED`/`FAILED` ever recorded after it. Does not match the defined `msa-hang` signature (that requires a `test_inference_writes_outputs[msa-...]` case, not `test_template_lowers_rmsd`), so recorded `unclassified` rather than guessed. First cap-hit on this leg since 10-22. |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 123872894870 | 03:24:13–03:24:20 (7s) | **FAILED** in `Run actions/checkout@v7`'s workspace-clean sub-step: `##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'`. Identical to 10-29's failure — same runner (`omsf-amd-aupcloud`), same file. The 10-29 entry's prediction that this would block every subsequent run until manually cleared has held. Checkout never completed; no test or build step ran. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 123874622635 | 24 min |

### Assessment

No code regression indicated — the one job that ran to completion (cuda13 Brev) passed clean on tonight's commit (`ac128070`, PR #486). **Flagged for a human:** (1) the AMD self-hosted runner `omsf-amd-aupcloud` has now failed two consecutive nights (10-29, 10-30) on the identical `EACCES` unlink of `.pytest_cache/.gitignore` — this needs a manual `sudo rm -rf`/ownership fix on the runner host itself, this log cannot clear it; (2) the cuda12 Brev leg's 60-minute cap-hit is the first since 10-22 and happened mid-way through a template-RMSD test, not an MSA-server call — worth a look in case it's a new hang rather than one-off infra variance, but there isn't enough evidence tonight to classify it further.

---

## 2026-10-31

**Cause:** `unclassified` × 1 — the AMD self-hosted runner's recurring workspace-permission fault; both Brev CUDA legs passed clean.

- **Run ID:** [41163871779](https://github.com/aqlaboratory/openfold-3/actions/runs/41163871779) (run #361, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `ab517c1bb4c09e604277b8c26a4328e372acaa2c` (PR #488 "fix: keep CCD stereochemistry for polymer residues built from a sequence", new since run #359/10-30's `ac128070`)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 124427110665 | 03:19:30–03:19:36 (6s) | **FAILED** in `Run actions/checkout@v7`'s workspace-clean sub-step: `##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'`. Identical to 10-29's and 10-30's failures — same runner (`omsf-amd-aupcloud`), same file. Third consecutive night. Checkout never completed; no test or build step ran. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 124428480992 | 25 min |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 124428541159 | 24 min |

### Assessment

No code regression indicated — both Brev CUDA legs passed clean on tonight's commit (`ab517c1b`, PR #488 — CCD stereochemistry fix for polymer residues built from a sequence). **Flagged for a human:** the AMD self-hosted runner `omsf-amd-aupcloud` has now failed three consecutive nights (10-29, 10-30, 10-31) on the identical `EACCES` unlink of `.pytest_cache/.gitignore` during `actions/checkout`'s workspace-clean step — this needs a manual `sudo rm -rf`/ownership fix on the runner host itself (or a change to `actions/checkout`'s `clean` behavior to tolerate the stray file); this log cannot clear it, and the issue has now blocked every `test-pixi-amd` run since it first appeared.

---

## 2026-11-01

**Cause:** `unclassified` × 1 — the AMD self-hosted runner's recurring workspace-permission fault, fourth consecutive night; both Brev CUDA legs passed clean.

- **Run ID:** [41268908942](https://github.com/aqlaboratory/openfold-3/actions/runs/41268908942) (run #363, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `ab517c1bb4c09e604277b8c26a4328e372acaa2c` (unchanged since run #361/10-31)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 124737415475 | 03:22:21–03:22:26 (5s) | **FAILED** in `Run actions/checkout@v7`'s workspace-clean sub-step: `##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'`. Identical to 10-29/10-30/10-31's failures — same runner (`omsf-amd-aupcloud`), same file. Fourth consecutive night. Checkout never completed; no test or build step ran. The subsequent "Run docker run ... --entrypoint chown" step also failed (`docker: invalid reference format`), but as an unrelated secondary effect of the test image tag never having been built (that step is gated behind the skipped build step) — not itself diagnostic. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 124738573280 | 23 min |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 124738528722 | 22 min |

### Assessment

No code regression indicated — both Brev CUDA legs passed clean on tonight's commit (`ab517c1b`, unchanged since 10-31). **Flagged for a human:** (1) the AMD self-hosted runner `omsf-amd-aupcloud` has now failed four consecutive nights (10-29 through 11-01) on the identical `EACCES` unlink of `.pytest_cache/.gitignore` — this needs a manual `sudo rm -rf`/ownership fix on the runner host itself, this log cannot clear it; (2) both Brev legs' `stop-brev-runner` cleanup jobs (job IDs 124743078224, 124743240181) failed tonight with `Command '['brev', 'ls', '--json']' returned non-zero exit status 1` / "Failed to remove instances check your provider console" — this runs after the test job completes and does not affect either leg's PASSED result, but may leave Brev instances running; worth a check of the Brev console for orphaned instances. This is a new signature, not seen on 10-29/10-30/10-31, and matches none of this log's seven defined classes, so it is noted here rather than classified.

---

## 2026-11-02

**Cause:** `unclassified` × 1 — the AMD self-hosted runner's recurring workspace-permission fault, fifth consecutive night; both Brev CUDA legs passed clean.

- **Run ID:** [41382737555](https://github.com/aqlaboratory/openfold-3/actions/runs/41382737555) (run #365, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `ab517c1bb4c09e604277b8c26a4328e372acaa2c` (unchanged since run #361/10-31)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 125076854941 | 03:22:24–03:22:31 (7s) | **FAILED** in `Run actions/checkout@v7`'s workspace-clean sub-step: `##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'`. Identical to 10-29/10-30/10-31/11-01's failures — same runner (`omsf-amd-aupcloud`), same file. Fifth consecutive night. Checkout never completed; no test or build step ran. The subsequent "Run docker run ... --entrypoint chown" step also failed (`docker: invalid reference format`), an unrelated secondary effect of the test image never having been built (gated behind the skipped build step) — not itself diagnostic. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 125078642249 | 23 min |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 125078571579 | 22 min |

### Assessment

No code regression indicated — both Brev CUDA legs passed clean on tonight's commit (`ab517c1b`, unchanged since 10-31). **Flagged for a human:** (1) the AMD self-hosted runner `omsf-amd-aupcloud` has now failed five consecutive nights (10-29 through 11-02) on the identical `EACCES` unlink of `.pytest_cache/.gitignore` — this needs a manual `sudo rm -rf`/ownership fix on the runner host itself, this log cannot clear it; (2) the cuda13 Brev leg's `stop-brev-runner` cleanup job (job 125085096942) failed tonight with `Failed to remove instances check your provider console: Brev instances were not deleted: runner-5ylpwt09` — this runs after the test job completes and does not affect the leg's PASSED result, but may leave a Brev instance running; worth a check of the Brev console for an orphaned `runner-5ylpwt09` instance. cuda12's `stop-brev-runner` succeeded tonight.

---

## 2026-11-16

**Cause:** `code` × 3 — all three in-scope jobs failed on the identical pytest signature; both Brev CUDA legs and the AMD leg hit an external ColabFold MSA server timeout mid-run.

- **Run ID:** [43798012521](https://github.com/aqlaboratory/openfold-3/actions/runs/43798012521) (run #394 per this log's numbering, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `c3934bb8453a50410e4273b23f7d7e34a53de92d` (unchanged since run #392/11-15; PR #512, "Add an openfold3-rocm10 pixi env")

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 133071183182 | 03:37:21–03:59:35 (22m14s, "Run integration test" step) | **FAILED**: `FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` (`1 failed, 50 passed, 1 skipped, 1953 deselected`). Preceding log shows 6 retries of `colabfold_msa_server.py`'s `download()`, each hitting `urllib3.exceptions.ReadTimeoutError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`, before pytest gave up and exited 1 (`--maxfail`-style stop after 1 failure). |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | 133073017337 | 03:46:09–03:59:22 (13m13s, "Run integration test" step) | **FAILED**: `FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` (`1 failed, 47 passed, 1953 deselected`). Same `colabfold_msa_server.py` retry-then-timeout pattern as the AMD leg. |
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | 133073029436 | 03:51:32–04:05:09 (13m37s, "Run integration test" step) | **FAILED**: `FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` (`1 failed, 47 passed, 1953 deselected`). Same pattern as the other two legs. |

### Passing jobs

None — all three in-scope jobs failed tonight. (The `start-brev-runner` / `stop-brev-runner` support jobs for both Brev legs succeeded; only the `test-openfold-docker-pixi*` test jobs themselves failed.)

### Assessment

No evidence of an OpenFold3 code regression: all three runners (two independent Brev CUDA instances plus the dedicated AMD host) failed on the exact same pytest case family (`test_inference_writes_outputs[msa-*-ubiquitin]`) with the exact same exception (`requests.exceptions.ConnectionError` wrapping `urllib3.exceptions.ReadTimeoutError` against `api.colabfold.com:443`) within a 40-minute window on an unchanged commit (`c3934bb8`, unchanged since 11-15's clean run). This is consistent with a transient outage or rate-limit on the external ColabFold MSA server, not a defect in this repository. It is filed under `code` rather than a dedicated infra bucket only because this log's classification table has no `msa-server-unavailable` class and the literal `msa-hang` signature (`CANCELLED` at the timeout cap, or the exact string `TimeoutError: MSA server`) does not match — these jobs completed as `failure` (pytest's own `--maxfail`-equivalent exit), not `cancelled`, and the log shows `ReadTimeoutError`/`ConnectionError`, not `TimeoutError: MSA server`. **Flagged for a human:** consider adding a dedicated classification bucket for ColabFold MSA server outages (distinct from `msa-hang`'s cancellation-based signature) if this recurs, since three simultaneous failures on an unchanged commit, all against the same external host, strongly suggests the MSA server side rather than this codebase. No action needed against `main` itself.

---

## 2026-11-17

**Cause:** `unclassified` × 2 — two new non-pass signatures tonight, neither matching this log's seven defined classes; the AMD leg passed clean.

- **Run ID:** [44009624638](https://github.com/aqlaboratory/openfold-3/actions/runs/44009624638) (run #396 per this log's numbering, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `6f2d059af63ea9d4747c1e9c037a5c13e463362c` (merge PR #514 "Recommend ROCm 10 and add rocm10 to the AMD integration matrix", new since run #394/11-16's `c3934bb8`)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 133793215812 | 03:21:45–03:21:48 (3s, "Create Brev runner" step) | **FAILED**: `tls: failed to verify certificate: x509: certificate is valid for 491a065969ac868b34dd6908026a488a.7329f305b50dc87bb15ebc8a6d9c784c.traefik.default, not brevapi.us-west-2-prod.control-plane.brev.dev` against the Brev API control-plane endpoint itself (`brevapi.us-west-2-prod.control-plane.brev.dev`) → `subprocess.CalledProcessError: Command '['brev', 'create', 'runner-mu609vh4', '--type', 'g5.4xlarge,g6.4xlarge', '--startup-script', '@/tmp/tmpuowfhvb9.sh', '--timeout', '900', '--jupyter=false']' returned non-zero exit status 1.` Does not match `aws-capacity` (wrong job name — this is `start-brev-runner`, not `start-aws-runner` — and a TLS handshake failure, not `InsufficientInstanceCapacity`). No Brev instance was ever created for this leg (the failure is on the very first API call, before instance-type retry begins), so nothing to tear down: `stop-brev-runner`'s "Delete Brev runner" step correctly no-opped (`skipped`, gated on `needs.start-brev-runner.outputs.mapping` being empty). `test-openfold-docker-pixi` for this leg never ran (`skipped`). |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 133793215530 | 03:21:50–03:22:11 (21s) | **CANCELLED**: successfully created Brev instance `runner-73wctabh` (`g5.4xlarge`, created 03:21:58Z), then while "Waiting for instance(s) to be ready..." received `KeyboardInterrupt` → `##[error]The operation was canceled.` at 03:22:11Z. No `timeout-minutes` cap was reached (21s elapsed) and no newer run exists in this leg's concurrency group, so this reads as a matrix fail-fast cancellation triggered by the sibling cuda12 leg's failure (cuda12 completed failing at 03:21:48Z, ~23s before this cancellation — `test-pixi-cuda-brev`'s strategy sets no `fail-fast: false`, unlike `test-pixi-amd`'s). Because the cancellation happened before `start-brev-runner` could set its `mapping` output, `stop-brev-runner`'s "Delete Brev runner" step was also skipped for this leg (same `if: needs.start-brev-runner.outputs.mapping` gate) — **the already-created Brev instance `runner-73wctabh` was likely never torn down by this workflow run** and may be orphaned, the same kind of leak flagged on 11-01 and 11-02 for different reasons. `test-openfold-docker-pixi` for this leg never ran (`cancelled`). |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 133793215845 | 41 min |

### Assessment

No evidence of an OpenFold3 code regression — neither non-pass reached any test code; both were infrastructure-provisioning failures on the Brev CUDA path, and the AMD leg (a different, self-hosted runner) passed clean on the same commit. The primary incident (cuda12) is a TLS certificate-verification error against Brev's own control-plane API — `brevapi.us-west-2-prod.control-plane.brev.dev` served back a certificate issued for an internal Traefik hostname (`491a065969ac868b34dd6908026a488a.7329f305b50dc87bb15ebc8a6d9c784c.traefik.default`) instead of its own — which looks like a transient ingress/cert-rotation issue on Brev's side, not something fixable from this repository's CI config. cuda13 is a secondary, cascading cancellation of that same incident via GitHub's default matrix fail-fast, not an independent failure, so it is not double-counted as its own incident. Neither matches any of this log's seven defined signatures, so both are recorded `unclassified` rather than guessed into `aws-capacity` or any other bucket. **Flagged for a human:** (1) check the Brev console for an orphaned `runner-73wctabh` instance from the cuda13 cascade and delete it manually if present — `stop-brev-runner` never ran `brev delete` for either leg tonight, since both legs' `start-brev-runner` outputs were empty when it ran; (2) if this TLS signature recurs, consider whether `start-brev-gha-runner`'s pinned `brev` CLI needs a version bump (tonight's log shows `v0.6.335` is one release behind `v0.6.337`) or whether Brev support should be contacted; (3) consider setting `fail-fast: false` on `test-pixi-cuda-brev`'s matrix strategy (as `test-pixi-amd`'s already has), so one leg's independent provisioning failure doesn't prevent its sibling from getting a chance to run and report its own result.

---

## 2026-11-18

**Cause:** `unclassified` × 1 — recurrence of the AMD self-hosted runner's workspace-permission fault first seen 10-29 through 11-02 (absent 11-03 through 11-17 inclusive); both Brev CUDA legs passed clean, and both resolved 11-17's `start-brev-runner` TLS failure.

- **Run ID:** [44229867604](https://github.com/aqlaboratory/openfold-3/actions/runs/44229867604) (run #398 per this log's numbering, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `86c44062ee8ba56ab22e352fc51e0ba1fe306ead` (merge PR #515 "update Brev runner actions to latest releases" and PR #473 "fix/test-environ-isolation" (incl. PR #504 "fix: raise on ligand atoms that are not in their CCD entry"), new since run #396/11-17's `6f2d059a`)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 134551981644 | 03:21:43–03:21:50 (7s, `actions/checkout@v7`'s workspace-clean sub-step) | **FAILED**: `##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner-public/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'`. Same runner (`omsf-amd-aupcloud`) and same file as the 10-29 through 11-02 incidents, now recurring after a clean two-week gap (11-03 through 11-17, including both 11-16's MSA-timeout night and 11-17's Brev-incident night, where the AMD leg itself passed clean both times) and under a renamed working-directory path (`actions-runner-public` vs. the earlier `actions-runner`), consistent with the runner host having been reconfigured since it last misbehaved. Checkout never completed; no test or build step ran. The subsequent "Run docker run ... --entrypoint chown" step also failed (`docker: invalid reference format`), an unrelated secondary effect of the test image never having been built (gated behind the skipped build step) — not itself diagnostic. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 134554381459 | 24m27s |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 134554337782 | 23m51s |

### Assessment

No code regression indicated — both Brev CUDA legs passed clean on tonight's commit (`86c44062`, PR #515, "update Brev runner actions to latest releases"). Notably, both legs' `start-brev-runner` steps succeeded cleanly tonight, confirming that 11-17's TLS-certificate verification failure against Brev's control-plane API (`brevapi.us-west-2-prod.control-plane.brev.dev`) did not recur — PR #515 bumped the pinned `omsf-eco-infra/start-brev-gha-runner`/`stop-brev-gha-runner` action versions, which plausibly explains the fix, though this log cannot confirm causation directly. **Flagged for a human:** (1) the AMD self-hosted runner `omsf-amd-aupcloud` has recurred on the identical `EACCES` unlink of `.pytest_cache/.gitignore` first seen 10-29 through 11-02 — needs the same manual `sudo rm -rf`/ownership fix on the runner host, now apparently relocated to `/home/jan/actions-runner-public/` (previously `/home/jan/actions-runner/`); this log cannot clear it; (2) cuda12's `stop-brev-runner` cleanup job (job 134563663054) failed tonight with `Command '['brev', 'ls', '--json']' returned non-zero exit status 1.` / "Failed to remove instances check your provider console" — the same signature seen on 11-02 — this runs after the test job completes and does not affect cuda12's PASSED result, but may leave Brev instance `runner-bztn9wyc` running; worth a check of the Brev console for an orphaned instance. cuda13's `stop-brev-runner` succeeded tonight.

---

## 2026-11-19

**Cause:** `unclassified` × 1 — second consecutive night of the recurring AMD self-hosted runner's workspace-permission fault (first seen 10-29 through 11-02, recurred 11-18); both Brev CUDA legs passed clean.

- **Run ID:** [44450887173](https://github.com/aqlaboratory/openfold-3/actions/runs/44450887173) (run #400 per this log's numbering, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `86c44062ee8ba56ab22e352fc51e0ba1fe306ead` (unchanged since run #398, 11-18; PR #515 "update Brev runner actions to latest releases")

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 135314240722 | 03:21:45–03:21:51 (6s, `actions/checkout@v7`'s workspace-clean sub-step) | **FAILED**: `##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner-public/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'`. Identical signature, identical path (`actions-runner-public`), and identical runner (`omsf-amd-aupcloud`) to 11-18 — second consecutive night, no gap this time. Checkout never completed; no test or build step ran. The subsequent "Reclaim workspace ownership" step (`docker run ... --entrypoint chown`) also failed (`docker: invalid reference format`), the same unrelated secondary effect noted 11-18 — not itself diagnostic. |
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` | 135314293996 | 03:21:53–03:22:00 (7s) | **FAILED**: identical signature, same step, same runner, ~8s after the rocm7 leg — both AMD matrix legs share the one `omsf-amd-aupcloud` runner and the same dirty workspace. Not one of this log's three tracked jobs (added by PR #514, not in scope); noted here for completeness only, not double-counted as a separate incident. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 135316631310 | 24m26s |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 135316721666 | 24m00s |

### Assessment

No code regression indicated — both Brev CUDA legs passed clean on tonight's unchanged commit (`86c44062`). The AMD runner's `EACCES` unlink of `.pytest_cache/.gitignore` has now recurred two nights running (11-18, 11-19) with no gap between them, under the renamed `actions-runner-public` working-directory path, affecting both AMD matrix legs (`rocm7`, `rocm10`) identically each night. This does not match any of `aws-outage-failures.md`'s three signatures (`aws-capacity`, `gpu-unavailable`, `runner-offline`) — the runner picks the job up immediately, it is not a capacity or GPU-availability issue, and it is not a provisioning/queue problem — so it remains `unclassified` per this log's rule, rather than guessed into another bucket. **Flagged for a human, now two nights running:** a stray `.pytest_cache/.gitignore` (or its containing directory) on the `omsf-amd-aupcloud` runner host under `/home/jan/actions-runner-public/_work/openfold-3/openfold-3/` is owned by a different user/permission set than the runner process, and needs a manual `sudo rm -rf`/ownership fix directly on the host — this log cannot clear it from here. If it recurs a third night, consider whether the workflow's checkout step needs an explicit pre-clean (e.g. `docker run --entrypoint chown ...` *before* checkout rather than only after) to make the runner self-healing.

---

## 2026-11-21

**Cause:** `unclassified (log unavailable)` × 1 — AMD leg failed mid "Build and push test image" step; the job log could not be retrieved from the Actions API or the run-level log archive (`BlobNotFound`/HTTP 404), so the failure cannot be classified from its signature line. Both Brev CUDA legs passed clean.

- **Run ID:** [44860634719](https://github.com/aqlaboratory/openfold-3/actions/runs/44860634719) (run #405, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `4b59bbf39a31b4aef7c33e5b567d25d7b4a61bf3` (unchanged since run #403, 11-20)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 136712948366 | 03:20:55–03:23:35 (2m40s, "Build and push test image" step, per job step API) | **FAILED**: job log unavailable — the Actions jobs-logs API (`.../actions/jobs/136712948366/logs`) and a direct download of the full run-level log archive (`.../actions/runs/44860634719/logs`) both fail to produce content for this job; the API returns HTTP 404 with an underlying `BlobNotFound` error, and the archive itself contains logs only for the two Brev CUDA jobs, none for either AMD job. The job step timeline shows "Build and push test image" started at 03:20:55 and the job concluded `failure` at 03:23:35 with no later step ever starting ("Create parameter cache directory" onward stayed `pending`), but the actual error line cannot be confirmed from here. Classified `unclassified (log unavailable)` per this log's rule — never bin on a guess. |
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` | 136713746908 | 03:25:19–03:27:48 (2m29s, same step) | **FAILED**: identical pattern — same step, same runner (`omsf-amd-aupcloud`), log equally unavailable. Not one of this log's three tracked jobs (added by PR #514); noted for completeness only, not double-counted as a separate incident. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 136714713210 | 44m00s |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 136714726770 | 38m06s |

### Assessment

No code regression indicated on the Brev CUDA side — both legs passed clean on `main` @ `4b59bbf3` (unchanged since 11-20). The AMD leg's failure is new in kind: unlike the `.pytest_cache/.gitignore` EACCES unlink seen 10-29–11-02 and again 11-18/11-19 (which failed early at `actions/checkout@v7`, with a readable log each time), tonight's failure happened later, inside "Build and push test image," and both AMD jobs' logs are entirely missing — not merely terse, but absent — from both the per-job Actions API and the run-level log archive, while the same archive successfully contained full logs for the two Brev jobs from the same run. This points at a problem specific to the self-hosted `omsf-amd-aupcloud` runner's log upload (or the runner itself, mid-build) rather than necessarily a build failure proper. **Flagged for a human:** check the `omsf-amd-aupcloud` host directly for the actual Docker build error and for whether its Actions Runner log-upload path is healthy — this log cannot recover the signature remotely, so this entry cannot be upgraded from `unclassified` without that access.

---

## 2026-11-24

**Cause:** `unclassified` × 3 — both Brev CUDA legs failed identically at `start-brev-runner` with a Brev control-plane "internal server error" (not the `aws-capacity` signature); the AMD leg was cancelled at its 60-minute job timeout cap mid "Run integration test," with no MSA-related test running at the time. First fully non-clean night since this log began tracking the three-job scope (10-28).

- **Run ID:** [45319089243](https://github.com/aqlaboratory/openfold-3/actions/runs/45319089243) (run #411, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `6c5a857416c364ee79d2dfcee3a26b9fb0191de3` (merge PR #519 "ci: amd runner disk usage", new since run #409/#410, 11-23's `4b59bbf3`)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 138192945184 | 03:22:45–03:23:22 (37s, "Create Brev runner" step) | **FAILED**: `runner-9bnl6n6r: instance rpb1x7gwk failed: internal server error` → `1/1 instance(s) failed to become ready` → `subprocess.CalledProcessError: Command '['brev', 'create', 'runner-9bnl6n6r', ...]' returned non-zero exit status 1.` Does not match `aws-outage-failures.md`'s `aws-capacity` signature (`InsufficientInstanceCapacity`) — that exact string is absent; this is a generic Brev-side 500, not a capacity message. `test-openfold-docker-pixi` (the actual test job) never started, **SKIPPED**. Classified `unclassified` per this log's rule — never bin on a guess. |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 138192945530 | 03:22:45–03:23:17 (32s, "Create Brev runner" step) | **FAILED**: identical pattern, on a different instance (`runner-rd8ybvhx` / `instance xzgbljnnf failed: internal server error`), ~5s after cuda12's — same Brev control-plane fault signature as cuda12, but not a fail-fast cascade of it (the two `pixi_env` legs of `test-pixi-cuda-brev`'s matrix each call `start-brev-runner` independently; no shared `concurrency` group links them). `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified`. |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 138192945697 | 03:22:47–04:23:08 (60m21s job; "Run integration test" ran 03:43:29–04:22:59, 39m30s) | **CANCELLED**: `##[error]The operation was canceled.` immediately after the job's elapsed time reached its `timeout-minutes: 60` cap (job started 03:22:47; 60 minutes later is 04:22:47, matching the 04:22:59 cancel to within step-boundary granularity). "Build and push test image" (03:22:52–03:43:29, ~20m37s) and the parameter-cache steps completed normally; the cancel landed inside the pytest run. Last pytest line before the cancel: `openfold3/tests/test_of3_model.py::TestOF3Model::test_shape_large_eval[dtype=torch.float32]` **PASSED** at 04:22:51, followed by the next test's setup print (`Using default model settings for of3_all_atom`) but no node ID for that next test before the cancel — not a `test_inference_writes_outputs[msa-...]` case and no `TimeoutError: MSA server` line, so this does not match the `msa-hang` signature. Classified `unclassified`. |

### Passing jobs

None of the three tracked jobs passed tonight.

Not one of this log's three tracked jobs, but noted for completeness: `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (job 138215685961) was also **CANCELLED** at the same 60-minute cap (job started 04:23:10, cancelled 05:23:23 — immediately after the serial `rocm7` leg finished, since `max-parallel: 1`), not double-counted as a separate incident.

### Assessment

First fully non-clean night since this log began tracking the current three-job scope (10-28) — all three jobs failed or were cancelled, apparently for two unrelated causes. The two Brev CUDA legs hit an `internal server error` from Brev's own control-plane while provisioning the EC2 instance, a message not seen before in this log (distinct from 10-29–11-02's checkout EACCES, 11-17's TLS-certificate mismatch, or 11-02's `brev ls --json` cleanup failure) and explicitly not a match for the `aws-capacity` signature (`InsufficientInstanceCapacity`) tracked in `aws-outage-failures.md` — this looks infrastructure-shaped (a transient 5xx from a third-party provisioning API) but per this log's rule it cannot be binned there without the exact signature string, so it stays `unclassified` here instead. The AMD leg's cancellation is a plain timeout-cap hit with no error of its own — the pytest run was progressing normally (the prior test passed) when the 60-minute job budget ran out; nothing points to an MSA-server hang specifically. **Flagged for a human:** (1) check the Brev/OMSF-Brev console for whether `runner-9bnl6n6r` and `runner-rd8ybvhx` were left in a bad state after their "internal server error," and whether this was a known Brev-side incident tonight (both failures 5 seconds apart suggests a shared transient fault on Brev's side rather than two independent errors); (2) consider whether the AMD `rocm7` leg's `timeout-minutes: 60` is now too tight — "Build and push test image" alone took ~20m37s tonight (consistent with other recent nights), leaving under 40 minutes for the full `pytest -m "slow or gpu"` suite, and this is the first time this log has seen that budget exhausted without an earlier-step fault eating into it.

---

## 2026-11-27

**Cause:** `unclassified` × 2 — cuda13's `start-brev-runner` failed with a new Brev-side message ("build failed" on the created instance, not the 11-24 "internal server error"); cuda12's instance provisioned fine but the job was cancelled ~24s after cuda13's failure, with no `fail-fast`/`concurrency`/timeout mechanism in the workflow to explain it (classified `manual` by elimination). AMD `rocm7` passed clean.

- **Run ID:** [45933775173](https://github.com/aqlaboratory/openfold-3/actions/runs/45933775173) (run #417, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `24a78713a4d94effdbad300df3abba8db3cd09f2` (unchanged since run #415/#416, 11-26)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 140292148167 | 03:22:39–03:27:03 (4m24s, "Create Brev runner" step) | **FAILED**: instance `runner-b6oia5g9` created at 03:22:46, then `runner-b6oia5g9: instance oaxudkr8o failed: build failed` at 03:27:02 → `1/1 instance(s) failed to become ready: instance oaxudkr8o failed: build failed` → `subprocess.CalledProcessError: Command '['brev', 'create', 'runner-b6oia5g9', '--type', 'g5.4xlarge,g6.4xlarge', '--startup-script', '@/tmp/tmpwsuwg02e.sh', '--timeout', '900', '--jupyter=false']' returned non-zero exit status 1.` Does not match `aws-outage-failures.md`'s `aws-capacity` signature (`InsufficientInstanceCapacity`, absent) or `gpu-unavailable`. New message, distinct from 11-24's "internal server error." `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified` per this log's rule — never bin on a guess. |
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 140292147929 | 03:22:44–03:27:27 (4m43s, "Create Brev runner" step) | **CANCELLED**: instance `runner-v60cwfp8` created successfully at 03:22:50 (`g5.4xlarge Success!`), then while "Waiting for instance(s) to be ready..." received a `KeyboardInterrupt` at 03:27:27 → `##[error]The operation was canceled.` — no error of its own, no `InsufficientInstanceCapacity`/CUDA-busy/MSA signature. Ruled out as a `timeout-minutes` cap hit (job ran 4m43s; `start-brev-runner` has no `timeout-minutes` set, and the dependent `test-openfold-docker-pixi`'s 60m cap was never reached — that job shows **cancelled** too, cascading from this one, not independently timed out). Ruled out as concurrency-supersession (`concurrency.group` includes `${{ matrix.pixi_env }}`, so cuda12 and cuda13 are in separate groups; only one primary-slot run of this workflow fired in the ±1h window, confirmed via `gh api .../actions/workflows/integration-test.yml/runs`). By elimination: **manual**. Could not confirm the cancelling actor: `GET /repos/aqlaboratory/openfold-3/actions/runners` returns `403 Access to this GitHub Actions path is not permitted through this proxy` in this environment — same limitation as 11-06 and earlier in this log. Classified `unclassified`. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 140292148207 | 44m21s (03:22:22–04:06:43) |

### Assessment

Both Brev CUDA legs failed/cancelled tonight, 24s apart, but the workflow (`.github/workflows/integration-test.yml`) has `fail-fast: false` explicitly set on this matrix and gives each `pixi_env` leg its own `concurrency.group`, so neither GitHub's built-in matrix fail-fast nor this workflow's own concurrency cancellation explains cuda12 being cancelled right after cuda13 failed — recorded as `manual` by elimination, the same reasoning (and the same blocked `/actions/runners` endpoint) this log used on 11-06. cuda13's failure message ("build failed" on the Brev-provisioned instance) is new to this log, distinct from 11-24's "internal server error," so it cannot be merged into that prior incident or into `aws-outage-failures.md`'s `aws-capacity` signature. The AMD `rocm7` leg was unaffected, passing clean in 44m21s. Main was unchanged at `24a7871` (PR #505) since 11-26, so neither fault is attributable to a code change landing tonight. **Flagged for a human:** (1) check the Brev/OMSF-Brev console for instance `oaxudkr8o`'s build log to see what "build failed" means on Brev's side (image build vs. startup-script failure); (2) check whether anyone or any automation issued a manual cancel against run #417 — this log cannot see cancelling actors through this environment's GitHub Actions API proxy restriction (`/actions/runners` returns 403), so this needs to be checked directly in the Actions UI or audit log.

---

## 2026-11-28

**Cause:** `unclassified` × 2 — both Brev CUDA legs failed at `start-brev-runner` with `instance ... failed: build failed`, the same message first seen on 11-27's cuda13 leg, now hitting both legs tonight. AMD `rocm7` passed clean.

- **Run ID:** [46102465817](https://github.com/aqlaboratory/openfold-3/actions/runs/46102465817) (run #419, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `5f594721a9bece07d50168b0280f8994185cb0de` (merge PR #526 "Revert \"test(templates): characterize where the preprocessor gets template structures\"", new since run #417/#418, 11-27's `24a7871`)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 140847757685 | 03:21:34–03:26:32 (4m58s; "Create Brev runner" step 03:21:51–03:26:31) | **FAILED**: instance `runner-4ltqtgp7` created at 03:21:57 (`g5.4xlarge Success!`), then `runner-4ltqtgp7: instance j9tidzauy failed: build failed` at 03:26:30 → `1/1 instance(s) failed to become ready: instance j9tidzauy failed: build failed` → `subprocess.CalledProcessError: Command '['brev', 'create', 'runner-4ltqtgp7', '--type', 'g5.4xlarge,g6.4xlarge', '--startup-script', '@/tmp/tmp6hw7fyfk.sh', '--timeout', '900', '--jupyter=false']' returned non-zero exit status 1.` Does not match `aws-outage-failures.md`'s `aws-capacity` signature (`InsufficientInstanceCapacity`, absent) or `gpu-unavailable`. Same "build failed" wording as 11-27's cuda13 failure. `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified` per this log's rule — never bin on a guess. |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 140847757691 | 03:21:34–03:31:19 (9m45s; "Create Brev runner" step 03:21:50–03:31:18) | **FAILED**: instance `runner-is5oyd5f` created at 03:21:56 (`g5.4xlarge Success!`), then `runner-is5oyd5f: instance lqtgp8k3f failed: build failed` at 03:31:17 → identical cascade to cuda12's tonight (`subprocess.CalledProcessError: ... 'brev', 'create', 'runner-is5oyd5f', ...`), on a separate instance, ~4m40s after cuda12's own failure. `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified`. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 140847757423 | 36m05s (03:21:33–03:57:38) |

### Assessment

Both Brev CUDA legs failed tonight on the exact `instance ... failed: build failed` message that first appeared on 11-27's cuda13 leg (run #417) — tonight it hit both legs instead of just one, and cuda12/cuda13 failed independently (each on its own instance, ~4m40s apart), not as a cascade (each `pixi_env` leg has its own `concurrency.group`, and `fail-fast: false` is set). A manual `workflow_dispatch` run fired by `jandom` on 11-27 at 15:24 UTC ([46024657547](https://github.com/aqlaboratory/openfold-3/actions/runs/46024657547), main still at `24a7871`) hit the identical string on both legs too (`instance 2ahdosfqn failed: build failed` on cuda13, `instance 71xcoukxe failed: build failed` on cuda12) — three occurrences of this exact message across roughly 16 hours now, each on a distinct Brev instance ID, which argues for a persistent fault in Brev's own instance build/startup-script path rather than three unrelated flukes. It still does not match the `aws-capacity` signature (`InsufficientInstanceCapacity`, absent from all three logs) or `gpu-unavailable`, so it stays `unclassified` rather than moving to `aws-outage-failures.md`. The AMD `rocm7` leg was unaffected, passing clean in 36m05s. Main advanced from `24a7871` to `5f59472` (PR #526) between 11-27's manual run and tonight's scheduled run, but PR #526 only reverts template-preprocessor test characterization commits — nothing in the Brev provisioning path — so the code change is not implicated. The same manual run's AMD `rocm7` leg also failed, but its log is unavailable (`BlobNotFound`/HTTP 404, same symptom as 11-21); noted for context only, not counted as a fourth in-scope occurrence. **Flagged for a human:** (1) this is now the third "build failed" occurrence in 16 hours (11-27 15:29 UTC ×2, 11-28 03:26/03:31 UTC ×2) — check the Brev/OMSF-Brev console or support channel for an ongoing incident with the `g5.4xlarge`/`g6.4xlarge` instance build pipeline, since a transient one-off no longer explains this; (2) if the Brev-side cause turns out to be `InsufficientInstanceCapacity` surfaced differently (e.g. wrapped by the "build failed" message rather than quoted verbatim), the `aws-capacity` signature in `aws-outage-failures.md` may need broadening to catch this wording — flagging rather than reclassifying unilaterally, per this log's rule against binning on a guess.

---

## 2026-11-29

**Cause:** `unclassified` × 2 — both Brev CUDA legs failed at `start-brev-runner` with the same `instance ... failed: build failed` message seen 11-27–11-28, hitting both legs again (as on 11-28). AMD `rocm7` passed clean.

- **Run ID:** [46220054398](https://github.com/aqlaboratory/openfold-3/actions/runs/46220054398) (run #421, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `5f594721a9bece07d50168b0280f8994185cb0de` (unchanged since run #419/#420, 11-28)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 141212496898 | 03:22:22–03:27:23 (5m1s; "Create Brev runner" step 03:22:35–03:27:22) | **FAILED**: instance `runner-34q4jext` created at 03:22:43 (`g5.4xlarge Success!`), then `runner-34q4jext: instance 4490a3lo9 failed: build failed` at 03:27:21 → `1/1 instance(s) failed to become ready: instance 4490a3lo9 failed: build failed` → `subprocess.CalledProcessError: Command '['brev', 'create', 'runner-34q4jext', '--type', 'g5.4xlarge,g6.4xlarge', '--startup-script', '@/tmp/tmphwe6mubh.sh', '--timeout', '900', '--jupyter=false']' returned non-zero exit status 1.` Same "build failed" wording as 11-27/11-28. Does not match `aws-outage-failures.md`'s `aws-capacity` signature (`InsufficientInstanceCapacity`, absent) or `gpu-unavailable`. `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified` per this log's rule — never bin on a guess. |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 141212496573 | 03:22:22–03:27:24 (5m2s; "Create Brev runner" step 03:22:44–03:27:22) | **FAILED**: instance `runner-1wvimgib` created at 03:22:50 (`g5.4xlarge Success!`), then `runner-1wvimgib: instance nrl1zu5pb failed: build failed` at 03:27:21 → identical cascade to cuda12's tonight (`subprocess.CalledProcessError: ... 'brev', 'create', 'runner-1wvimgib', ...`), on a separate instance, landing within ~1s of cuda12's own failure. `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified`. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 141212496988 | 34m52s (03:22:22–03:57:14) |

### Assessment

Fourth occurrence of the exact `instance ... failed: build failed` Brev signature in roughly 3 nights now (11-27 ×1 scheduled + ×2 same-day manual dispatch, 11-28 ×2, now 11-29 ×2) — six total failed legs across four separate runs, each on its own distinct Brev instance ID. Tonight's two failures landed within ~1 second of each other (03:27:21 cuda12, 03:27:21–22 cuda13), the tightest clustering yet, reinforcing that this is a shared upstream Brev-side fault rather than independent coincidences. Main unchanged at `5f59472` since 11-28, ruling out a code-side cause. Still does not match the `aws-capacity` signature (`InsufficientInstanceCapacity`, absent in every occurrence) or `gpu-unavailable`, so it stays `unclassified` rather than moving to `aws-outage-failures.md`. The AMD `rocm7` leg was unaffected, passing clean in 34m52s, comfortably inside its `timeout-minutes: 60` cap. **Flagged for a human:** this signature has now persisted across 3 consecutive nightly runs plus one same-day manual dispatch (6 failed legs total, 11-27 through 11-29) — this reads as an active, ongoing incident with the `g5.4xlarge`/`g6.4xlarge` Brev instance build pipeline that needs direct attention from whoever manages the Brev/OMSF-Brev account, not just continued logging here.

---

## 2026-11-30

**Cause:** `unclassified` × 2 — both Brev CUDA legs failed at `start-brev-runner` with the same `instance ... failed: build failed` message seen every night since 11-27. AMD `rocm7` passed clean.

- **Run ID:** [46346914830](https://github.com/aqlaboratory/openfold-3/actions/runs/46346914830) (run #423, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `5f594721a9bece07d50168b0280f8994185cb0de` (unchanged since run #421/#422, 11-29)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 141611241591 | 03:24:55–03:30:00 (5m5s; "Create Brev runner" step 03:25:16–03:29:58) | **FAILED**: instance `runner-e56hvc4i` created at 03:25:21 (`g5.4xlarge Success!`), then `runner-e56hvc4i: instance qnyxiqiw4 failed: build failed` at 03:29:57 → `1/1 instance(s) failed to become ready: instance qnyxiqiw4 failed: build failed` → `subprocess.CalledProcessError: Command '['brev', 'create', 'runner-e56hvc4i', '--type', 'g5.4xlarge,g6.4xlarge', '--startup-script', '@/tmp/tmpm1qyqjh6.sh', '--timeout', '900', '--jupyter=false']' returned non-zero exit status 1.` Same "build failed" wording as 11-27 through 11-29. Does not match `aws-outage-failures.md`'s `aws-capacity` signature (`InsufficientInstanceCapacity`, absent) or `gpu-unavailable`. `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified` per this log's rule — never bin on a guess. |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 141611241274 | 03:24:55–03:29:59 (5m4s; "Create Brev runner" step 03:25:10–03:29:58) | **FAILED**: instance `runner-e7vfbqd1` created at 03:25:18 (`g5.4xlarge Success!`), then `runner-e7vfbqd1: instance 2gu8te6qz failed: build failed` at 03:29:57 → identical cascade to cuda12's tonight (`subprocess.CalledProcessError: ... 'brev', 'create', 'runner-e7vfbqd1', ...`), on a separate instance. `test-openfold-docker-pixi` never started, **SKIPPED**. Classified `unclassified`. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 141611241623 | 35m8s (03:24:55–04:00:03) |

### Assessment

Fifth consecutive night (11-27 through 11-30) with the exact `instance ... failed: build failed` Brev signature hitting one or both CUDA legs — tonight both cuda12 and cuda13 failed again, the fourth straight night both legs failed together (11-28, 11-29, 11-30), following 11-27's single-leg occurrence. Main unchanged at `5f59472` since 11-28, ruling out a code-side cause for tonight specifically. Still does not match the `aws-capacity` signature (`InsufficientInstanceCapacity`, absent in every occurrence) or `gpu-unavailable`, so it stays `unclassified` rather than moving to `aws-outage-failures.md`. The AMD `rocm7` leg was unaffected, passing clean in 35m8s, comfortably inside its `timeout-minutes: 60` cap. **Flagged for a human:** this signature has now persisted across 4 consecutive nightly runs (11-27 through 11-30, plus the 11-27 same-day manual dispatch — 7 failed legs total) — this remains an active, ongoing incident with the `g5.4xlarge`/`g6.4xlarge` Brev instance build pipeline that needs direct attention from whoever manages the Brev/OMSF-Brev account, not just continued logging here.

---

## 2026-12-01

**Cause:** `code` × 3 — all three in-scope legs (`test-pixi-cuda-brev` cuda12/cuda13, `test-pixi-amd` rocm7) independently failed the identical pytest case against an external ColabFold MSA-server timeout; Brev provisioning itself succeeded cleanly tonight, ending the 11-27–11-30 "build failed" streak.

- **Run ID:** [46569011022](https://github.com/aqlaboratory/openfold-3/actions/runs/46569011022) (run #425, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `e8e7e4f7be1b94782c382cee6b02ccd8a69ae9dc` (merge PR #525 "chore: update to pixi 0.85", new since run #423/#424's `5f59472`)

### Failed jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | 142377789234 | 03:36:47–03:56:29 (19m42s; "Run integration test" step 03:42:16–03:56:18) | **FAILED**: `start-brev-runner` succeeded cleanly (03:30:26–03:36:46). pytest: `FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` Six retries logged (`colabfold_msa_server.py:279`/`283`, 03:52:06–03:56:06), each a `ReadTimeoutError`/`ConnectionError` against `api.colabfold.com`, before the test raised (`E requests.exceptions.ConnectionError: ...`, `openfold3/core/data/tools/colabfold_msa_server.py:269` in `download`). Classified `code` per this log's rules (a pytest `FAILED` line naming a test with a library-level exception) — the literal `TimeoutError: MSA server` `msa-hang` signature is not present (conclusion is `failure`, not `cancelled` at a timeout cap, and that exact string doesn't appear in the log, only `Timeout while fetching result from MSA server. Retrying...` and `TimeoutError: The read operation timed out`), so it does not qualify for that class despite the superficial resemblance. |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | 142377644119 | 03:36:25–03:52:48 (16m23s; "Run integration test" step 03:41:01–03:52:37) | **FAILED**: identical signature to cuda12 — same test case, same `api.colabfold.com` `ReadTimeoutError` after 6 retries, `FAILED ... test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` `start-brev-runner` succeeded cleanly (03:30:26–03:36:24). Classified `code`. |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 142375159762 | 03:30:25–03:55:54 (25m29s; "Run integration test" step 03:42:13–03:55:46) | **FAILED**: identical signature again — third leg to hit the same `test_inference_writes_outputs[msa-no_templates-ubiquitin]` / `api.colabfold.com` `ReadTimeoutError` tonight. Classified `code`. |

### Assessment

All three in-scope legs failed on the exact same pytest case and the exact same external-service error tonight — `api.colabfold.com` timing out on all three independent ColabFold MSA submissions, each after 6 retries over roughly 2.5–4.5 minutes. This is a recurring signature this log has classified `code` before (08-09, 08-11, 08-12, 09-08, 09-19) even though the root cause sits with an external API, not OF3's own code, per this log's strict matching rules (the `msa-hang` class requires either a `CANCELLED`-at-cap conclusion or the literal string `TimeoutError: MSA server`, neither of which is present here — tonight's jobs ran to a normal `failure` conclusion well inside their `timeout-minutes` caps). Notably, this is the **first fully clean Brev-provisioning night since 11-26** — both `start-brev-runner` steps succeeded without incident, ending the four-night (11-27–11-30) `instance ... failed: build failed` streak recorded in this file's prior entries — so tonight's failures are unrelated to that now-apparently-resolved issue. Main advanced from `5f59472` to `e8e7e4f` (PR #525, pixi 0.85 bump, files `docker/DOCKER.md`, `docker/Dockerfile.pixi`, `docs/source/Installation.md`, `pixi.toml`) between last night's run and tonight's; that diff does not touch the ColabFold MSA client (`openfold3/core/data/tools/colabfold_msa_server.py`), so the code change is not implicated. **Worth noting for a human:** if `api.colabfold.com` outages recur, consider whether the nightly suite should retry/skip this external-dependency test case rather than failing the whole job on a third-party timeout.

---

## 2026-12-06

**Cause:** `unclassified` — `test-pixi-cuda-brev (openfold3-cuda12)` failed at `start-brev-runner` with a signature not seen before in this log: Brev created the instance and reported it ready, but it never registered as a GitHub Actions runner within the action's wait window. cuda13 and AMD `rocm7` both passed clean.

- **Run ID:** [47602881548](https://github.com/aqlaboratory/openfold-3/actions/runs/47602881548) (run #436, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `2a40e80eaad3cf5f70c46b2590637af8e1ed114b` (unchanged since run #434/#435, 12-05)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 145934873810 | 03:22:06–03:57:37 (35m31s; "Create Brev runner" step 03:22:25–03:57:36) | **FAILED**: instance `runner-b4iycu1c` created at 03:22:33 (`g5.4xlarge Success! Created instance 'runner-b4iycu1c'`), `Waiting for instance(s) to be ready...`, then `Instance is ready!` at 03:37:33 — Brev's own provisioning succeeded. From 03:37:34 the action then polled GitHub for a registered runner named `runner-b4iycu1c` and got `Runner runner-b4iycu1c not found. Waiting...` every ~15s for 20m01s, until `gha_runner.gh.MissingRunnerLabel: Runner runner-b4iycu1c not found` → `RuntimeError: Timeout reached: Runner runner-b4iycu1c not found` at 03:57:35. No `InsufficientInstanceCapacity` (rules out `aws-capacity`), no CUDA-busy message (rules out `gpu-unavailable`), and this is not a GH-Actions-queue `QUEUED`/offline-runner-label case since the instance itself never failed to provision (rules out `runner-offline` as defined in this log, which is reserved for jobs stuck `QUEUED` with no runner picking them up). Does not match `msa-hang`, `parameter-cache`, `build-push`, or `code` either — the test job never started. Classified `unclassified` per this log's rule — never bin on a guess. `test-openfold-docker-pixi` **SKIPPED** as a direct consequence (GitHub Actions never ran the dependent job once `start-brev-runner` concluded `failure`). |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | 145944042429 | 03:57:39–03:58:06 (27s; "Delete Brev runner" step 03:58:00–03:58:05) | **FAILED** (cleanup): `Removing runner runner-b4iycu1c` → `Runner runner-b4iycu1c does not exist, skipping...` (consistent with the runner never having registered), then `Removing instances...` → `1 error occurred: * Bad Request` → `subprocess.CalledProcessError: Command '['brev', 'delete', 'runner-b4iycu1c']' returned non-zero exit status 1.` A downstream consequence of the `start-brev-runner` failure above, not a separate incident — noted for completeness, not counted as a second occurrence. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 145936551252 | 31m15s (03:28:17–03:59:32) |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 145934873741 | 48m04s (03:22:06–04:10:10) |

### Assessment

First non-passing night since 12-01, breaking a four-night clean streak (12-02 through 12-05). The cuda12 Brev leg's failure mode is new to this log: in every prior Brev-provisioning incident recorded here (11-27–11-30's "build failed" streak), Brev's own CLI rejected the create call outright and said so explicitly; tonight, Brev successfully created the instance and reported it `Instance is ready!` roughly 15 minutes after the create call, but the instance never showed up to GitHub as a self-hosted runner carrying the expected label, so the action's own 20-minute post-ready wait loop timed out. This could mean the instance's runner-registration startup script failed silently, networking from the instance to GitHub's Actions service was blocked, or the instance was ready on Brev's side but slow/stuck past the action's wait budget — this log's job-log access cannot distinguish between those without the instance's own boot/cloud-init log, which isn't exposed through the GitHub Actions API. Main unchanged at `2a40e80` since 12-05, ruling out a code-side cause. The cuda13 Brev leg (same commit, same cron slot, started within 11s of cuda12) and the AMD `rocm7` leg were both unaffected, passing clean — so this reads as isolated to the one cuda12 instance rather than a systemic Brev-wide issue tonight. **Flagged for a human:** (1) check the Brev/OMSF-Brev console for instance `runner-b4iycu1c`'s own boot/cloud-init log to see why the GitHub Actions runner service never registered; (2) the cleanup failure (`brev delete runner-b4iycu1c` → `Bad Request`) suggests the instance may still exist and be billing — worth confirming directly in the Brev console that it was actually torn down.

---

## 2026-12-07

**Cause:** `unclassified` — `test-pixi-cuda-brev (openfold3-cuda12)` failed at `start-brev-runner` with the identical signature as 12-06 (run #436): Brev created the instance and reported it ready, but it never registered as a GitHub Actions runner within the action's wait window. cuda13 and AMD `rocm7` both passed clean.

- **Run ID:** [47742169828](https://github.com/aqlaboratory/openfold-3/actions/runs/47742169828) (run #438, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `2a40e80eaad3cf5f70c46b2590637af8e1ed114b` (unchanged since run #434/#435/#436/#437, 12-05/12-06)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 146375625979 | 03:24:31–03:59:58 (35m27s; "Create Brev runner" step) | **FAILED**: instance `runner-gmkkez6t` created at 03:24:55 (`g5.4xlarge Success! Created instance 'runner-gmkkez6t'`), `Waiting for instance(s) to be ready...`, then `Instance is ready!` at 03:39:55 — Brev's own provisioning succeeded, same ~15-minute ready time as 12-06. From 03:39:56 the action then polled GitHub for a registered runner named `runner-gmkkez6t` and got `Runner runner-gmkkez6t not found. Waiting...` every ~15s for ~20m, until `gha_runner.gh.MissingRunnerLabel: Runner runner-gmkkez6t not found` → `RuntimeError: Timeout reached: Runner runner-gmkkez6t not found` at 03:59:56. No `InsufficientInstanceCapacity` (rules out `aws-capacity`), no CUDA-busy message (rules out `gpu-unavailable`), and the job itself ran (not stuck `QUEUED`), ruling out `runner-offline` as defined in this log. Does not match `msa-hang`, `parameter-cache`, `build-push`, or `code` either — the test job never started. Classified `unclassified` per this log's rule — never bin on a guess. `test-openfold-docker-pixi` **SKIPPED** as a direct consequence. |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | 146388240099 | 04:00:01–04:00:31 (30s; "Delete Brev runner" step) | **FAILED** (cleanup): `Removing runner runner-gmkkez6t` → `Runner runner-gmkkez6t does not exist, skipping...` (consistent with the runner never having registered), then `Removing instances...` → `1 error occurred: * Bad Request` → `subprocess.CalledProcessError: Command '['brev', 'delete', 'runner-gmkkez6t']' returned non-zero exit status 1.` A downstream consequence of the `start-brev-runner` failure above, not a separate incident. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 146378056334 | 30m26s (03:31:04–04:01:30) |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 146375625480 | 42m47s (03:24:31–04:07:18) |

### Assessment

Second consecutive night (12-06, 12-07) with the exact same Brev-runner-registration-timeout signature on the same job (cuda12): Brev's own provisioning succeeds and the instance reports ready within ~15 minutes, but the instance never shows up to GitHub as a registered self-hosted runner carrying the expected label, so the action's ~20-minute post-ready wait loop times out. Different instance ID both nights (`runner-b4iycu1c` on 12-06, `runner-gmkkez6t` tonight), ruling out a single bad instance and pointing instead at something systemic in the Brev→GitHub-Actions runner-registration path (startup script, networking egress from the instance to GitHub, or a timing issue that has gotten worse). Main unchanged at `2a40e80` for the third consecutive night (12-05 through 12-07), ruling out a code-side cause. The cuda13 Brev leg and the AMD `rocm7` leg were both unaffected both nights, passing clean — so this reads as isolated to the cuda12 leg specifically rather than a Brev-account-wide outage. **Flagged for a human:** two consecutive nights of the identical runner-registration timeout on the same matrix leg warrants a direct look at instance `runner-gmkkez6t` (and `runner-b4iycu1c` from 12-06, if still retained) in the Brev/OMSF-Brev console — specifically the instance's own boot/cloud-init or runner-agent log, which isn't exposed through the GitHub Actions API — to determine why the GitHub Actions runner service isn't registering. The repeated `brev delete` → `Bad Request` cleanup failure on both nights also suggests these instances may not be getting torn down and could be accruing cost; worth confirming directly in the Brev console.

---

## 2026-12-08

**Cause:** `unclassified` — both `test-pixi-cuda-brev (openfold3-cuda12)` and `test-pixi-cuda-brev (openfold3-cuda13)` failed at `start-brev-runner` with the same signature as 12-06 (run #436) and 12-07 (run #438): Brev created the instance and reported it ready, but it never registered as a GitHub Actions runner within the action's wait window. This is the first night the signature has hit both Brev legs in the same run. AMD `rocm7` passed clean.

- **Run ID:** [47978193416](https://github.com/aqlaboratory/openfold-3/actions/runs/47978193416) (run #440, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `2a40e80eaad3cf5f70c46b2590637af8e1ed114b` (unchanged since run #434/#435/#436/#437/#438/#439, 12-05 through 12-07)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 147180752832 | 03:21:45–03:57:31 (35m46s; "Create Brev runner" step) | **FAILED**: instance `runner-vzm24ox7` created at 03:22:14 (`g5.4xlarge Success! Created instance 'runner-vzm24ox7'`), `Waiting for instance(s) to be ready...`, `Timeout waiting for ready state` at 03:37:14, immediately followed by `Instance is ready!` at 03:37:15 — Brev's own provisioning succeeded. From 03:37:15 the action polled GitHub for a registered runner named `runner-vzm24ox7` and got `Runner runner-vzm24ox7 not found. Waiting...` every ~15s for ~20m14s, until `gha_runner.gh.MissingRunnerLabel: Runner runner-vzm24ox7 not found` → `RuntimeError: Timeout reached: Runner runner-vzm24ox7 not found` at 03:57:29. No `InsufficientInstanceCapacity` (rules out `aws-capacity`), no CUDA-busy message (rules out `gpu-unavailable`), job ran (not stuck `QUEUED`, rules out `runner-offline`); test job never started so `msa-hang`/`parameter-cache`/`build-push`/`code` don't apply. Classified `unclassified`. `test-openfold-docker-pixi` **SKIPPED** as a direct consequence. |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | 147195926240 | 03:57:33–03:57:56 (23s) | **FAILED** (cleanup, downstream consequence, not a separate incident). |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | 147180753015 | 03:21:45–03:57:25 (35m40s; "Create Brev runner" step) | **FAILED**: identical signature, same run: instance `runner-wbfvwnvc` created at 03:22:09, `Timeout waiting for ready state` at 03:37:09, `Instance is ready!` immediately after, then `RuntimeError: Timeout reached: Runner runner-wbfvwnvc not found` at 03:57:23. `test-openfold-docker-pixi` **SKIPPED** as a direct consequence. Classified `unclassified` for the same reasons as the cuda12 leg above. |
| `test-pixi-cuda-brev (openfold3-cuda13) / stop-brev-runner` | 147195886513 | 03:57:28–03:57:50 (22s) | **FAILED** (cleanup, downstream consequence). |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 147180753147 | 45m04s (03:21:45–04:06:49) |

### Assessment

Third consecutive night (12-06, 12-07, 12-08) of the Brev-runner-registration-timeout signature, and the first where it has taken out both Brev matrix legs in the same run rather than isolating to cuda12 (12-06, 12-07 both had cuda13 passing clean). Both legs tonight show the same shape: Brev's own provisioning reports `Instance is ready!` roughly 15 minutes after creation (consistent with the ~15-minute ready time seen on 12-06/12-07), but the instance never shows up to GitHub as a registered self-hosted runner carrying the expected label within the action's ~20-minute post-ready wait window. Different instance IDs each night and each leg (`runner-b4iycu1c` 12-06, `runner-gmkkez6t` 12-07, `runner-vzm24ox7`/`runner-wbfvwnvc` tonight), ruling out a single bad instance and reinforcing that this is systemic in the Brev→GitHub-Actions runner-registration path (startup script, egress networking from the instance to GitHub, or a timing/load issue). Main unchanged at `2a40e80` for the fourth consecutive night (12-05 through 12-08), ruling out a code-side cause. AMD `rocm7` leg unaffected, passing clean all three nights. **Flagged for a human, now more urgently given three consecutive nights and tonight's spread to both legs:** check the Brev/OMSF-Brev console directly for the instance boot/cloud-init or runner-agent logs (not exposed through the GitHub Actions API) to determine why the GitHub Actions runner service isn't registering, and confirm whether the repeatedly-failing `brev delete` cleanup calls (seen on 12-06 and 12-07, pattern likely continues tonight) are leaving orphaned billable instances.

---

## 2026-12-10

**Cause:** `code` — all three tracked jobs (both Brev CUDA legs plus the AMD `rocm7` leg), and the out-of-scope `rocm10` leg, failed on the same external ColabFold MSA-server outage: every pytest `FAILED` line is `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` This is the same signature classified `code` on 12-09 (that night isolated to the out-of-scope `rocm10` leg), but tonight it spread to every leg in the run — consistent with `api.colabfold.com` itself degrading or going unreachable for the full 03:26–04:14 window rather than anything runner- or code-side.

- **Run ID:** [48464415390](https://github.com/aqlaboratory/openfold-3/actions/runs/48464415390) (run #444, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `0e3294e12a06433efa960916456fb799cacda9c1` (unchanged since run #442/#443, 12-09)

### Failed jobs

| Job | Job ID | Test | Error |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | 148876468568 | `test_inference_writes_outputs[msa-no_templates-ubiquitin]@accelerator-serial`, `test_inference_writes_outputs[msa-templates-ubiquitin]@accelerator-serial`, `test_pocket_constraints.py::test_pocket_constraint_localizes_ligand@accelerator-serial` (3 failed, 2118 passed) | `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` on all 3 |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | 148876477689 | identical 3 test IDs as cuda12 (3 failed, 2118 passed) | identical `ConnectionError`/read-timeout on all 3 |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 148872655871 | `test_inference_writes_outputs[msa-templates-ubiquitin]` (1 failed) | same `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.`, preceded by 6 retries of `Error while fetching result from MSA server` |
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (out-of-scope leg) | 148882517594 | `test_inference_writes_outputs[msa-no_templates-ubiquitin]` (1 failed, stopped after first failure) | same signature |

### Cleanup

Both `stop-brev-runner` jobs (cuda12: 148892293561, cuda13: 148892923494) **succeeded** — no cleanup failure tonight, no orphaned-Brev-instance risk from this incident.

### Assessment

First night every tracked job has failed in the same run. All four failures (three tracked jobs plus the out-of-scope `rocm10` leg) share one external root cause rather than four independent incidents: `api.colabfold.com` was timing out on every ColabFold MSA-server request for the full ~48-minute run window. Classified `code` per this log's rule — each is a pytest `FAILED` line naming a test with a library exception (`requests.exceptions.ConnectionError`); none of `aws-capacity`/`gpu-unavailable`/`runner-offline` apply (all jobs ran to completion, no capacity/CUDA-busy messages), and `msa-hang` doesn't apply either since there's no literal `TimeoutError: MSA server` string and none of the jobs were `CANCELLED` at the timeout cap. Main unchanged at `0e3294e` since 12-09, ruling out a code-side regression — this reads as a transient outage on ColabFold's side, not an OF3 defect. Nothing to flag for Brev/runner infrastructure: both Brev cleanup jobs succeeded cleanly. No action needed beyond noting the outage; expect tomorrow's run to confirm whether this resolves.

---

## 2026-12-11

**Cause:** `unclassified` — `test-pixi-cuda-brev (openfold3-cuda12)` failed at `start-brev-runner` with the identical Brev-runner-registration-timeout signature as the 12-06–12-08 streak: Brev created the instance and reported it ready, but it never registered as a GitHub Actions runner within the action's wait window. cuda13 and AMD `rocm7` both passed clean; the out-of-scope `rocm10` leg also passed clean.

- **Run ID:** [48705826241](https://github.com/aqlaboratory/openfold-3/actions/runs/48705826241) (run #449, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `0e3294e12a06433efa960916456fb799cacda9c1` (unchanged since run #442/#443/#444/#445, 12-09/12-10)

### Failed/cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | 149716617216 | 03:26:45–04:02:18 (35m33s; "Create Brev runner" step) | **FAILED**: instance `runner-lziga6uw` created at 03:27:06 (`g5.4xlarge Success! Created instance 'runner-lziga6uw'`), `Waiting for instance(s) to be ready...`, then `Instance is ready!` at 03:42:07 — Brev's own provisioning succeeded. From there the action polled GitHub for a registered runner named `runner-lziga6uw` and got `Runner runner-lziga6uw not found. Waiting...` every ~15s for ~19m, until `gha_runner.gh.MissingRunnerLabel: Runner runner-lziga6uw not found` → `RuntimeError: Timeout reached: Runner runner-lziga6uw not found` at 04:02:18. No `InsufficientInstanceCapacity` (rules out `aws-capacity`), no CUDA-busy message (rules out `gpu-unavailable`), job ran to completion not stuck `QUEUED` (rules out `runner-offline` as defined in this log). Does not match `msa-hang`, `parameter-cache`, `build-push`, or `code` either — the test job never started. Classified `unclassified` per this log's rule. `test-openfold-docker-pixi` **SKIPPED** as a direct consequence. |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | 149731368612 | 04:02:21–04:02:42 (21s; "Delete Brev runner" step) | **FAILED** (cleanup): `Removing runner runner-lziga6uw` → `Runner runner-lziga6uw does not exist, skipping...` (consistent with the runner never having registered), then `Removing instances...` → `1 error occurred: * Bad Request` → `subprocess.CalledProcessError: Command '['brev', 'delete', 'runner-lziga6uw']' returned non-zero exit status 1.` A downstream consequence of the `start-brev-runner` failure above, not a separate incident. CLEANUP FAILURE — instance `runner-lziga6uw` may still be billing. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 149719728013 | 26m36s (03:34:02–04:00:38) |
| `test-pixi-cuda-brev (openfold3-cuda13) / stop-brev-runner` | **success** | 149730632530 | 8m20s (04:00:40–04:09:00) |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 149716616904 | 40m00s (03:26:44–04:06:44) |
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (out-of-scope leg) | **success** | 149733204828 | 43m57s (04:06:46–04:50:43) |

### Assessment

First recurrence of the Brev-runner-registration-timeout signature since the 12-06–12-08 streak, which ended with a clean 12-09 and a clean 12-10 on this front (12-10's failures were an unrelated ColabFold outage affecting all three tracked jobs, see that date's entry). Tonight the signature hit only the cuda12 leg — cuda13 ran clean in 26m36s, and both AMD legs (`rocm7`, `rocm10`) ran clean too — so this reads as isolated to the cuda12 leg rather than a Brev-account-wide outage, the same pattern as the first two nights of the earlier streak (12-06, 12-07) before it spread to both legs on 12-08. Different instance ID (`runner-lziga6uw`) than any prior night, ruling out a single bad instance. Main unchanged at `0e3294e` for the third consecutive night (12-09 through 12-11), ruling out a code-side cause. **Flagged for a human:** recurrence of the registration-timeout signature after two clean nights suggests the underlying Brev→GitHub-Actions runner-registration issue from 12-06–12-08 was not actually fixed, just intermittent — worth the same direct look at the Brev/OMSF-Brev console (instance boot/cloud-init or runner-agent log, not exposed through the GitHub Actions API) recommended in the 12-08 entry, and confirming whether `runner-lziga6uw` is still accruing cost after the failed `brev delete` cleanup call.

---

## 2026-12-12

**Cause:** `unclassified (log unavailable)` — the out-of-scope `test-pixi-amd (openfold3-rocm10)` leg concluded `failure`, but the job log could not be fetched to determine the actual signature. All three tracked jobs (both Brev CUDA legs, AMD `rocm7`) passed clean.

- **Run ID:** [48924997451](https://github.com/aqlaboratory/openfold-3/actions/runs/48924997451) (run #451, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `0e3294e12a06433efa960916456fb799cacda9c1` (unchanged since run #442/#443/#444/#445/#449, 12-09 through 12-11)

### Failed jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (out-of-scope leg) | 150486870660 | 04:09:45–04:27:46 (18m01s) | **FAILED**. `gh api repos/aqlaboratory/openfold-3/actions/jobs/150486870660/logs` returned HTTP 404 `BlobNotFound` on repeated attempts — log blob no longer available/not yet materialized. Job-steps metadata (`gh api .../actions/jobs/150486870660`) shows step 10 "Run integration test" left `status: in_progress`, `conclusion: null` even though the job's own conclusion is `failure` — a stale/inconsistent steps snapshot, not useful for classification on its own. Could not confirm `InsufficientInstanceCapacity` (`aws-capacity`), a CUDA-busy message (`gpu-unavailable`), a `QUEUED`-timeout pattern (`runner-offline`), an MSA timeout (`msa-hang`), a checkpoint-cache error (`parameter-cache`), a build/push failure (`build-push`), or a pytest `FAILED` line naming a test (`code`) — none of the Step-3 signatures could be verified without the log text. Classified `unclassified (log unavailable)` per this log's rule. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | **success** | 150473202913 | 6m17s (03:25:24–03:31:41) |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | **success** | 150473202953 | 6m10s (03:25:24–03:31:34) |
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 150475204945 | 29m54s (03:31:42–04:01:36) |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 150475163819 | 29m36s (03:31:35–04:01:11) |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | **success** | 150484369162 | 8m13s (04:01:39–04:09:52) |
| `test-pixi-cuda-brev (openfold3-cuda13) / stop-brev-runner` | **success** | 150484243126 | 8m36s (04:01:14–04:09:50) |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 150473202557 | 44m19s (03:25:24–04:09:43) |

### Assessment

All three tracked jobs (both Brev CUDA legs, AMD `rocm7`) ran clean tonight, ending the one-night Brev-registration-timeout blip from 12-11 with no recurrence — both `start-brev-runner` and `stop-brev-runner` succeeded on both legs with no orphaned-instance risk. The only non-pass tonight is the out-of-scope `rocm10` leg, which cannot be classified beyond `unclassified (log unavailable)` because GitHub's log-storage backend returned `BlobNotFound` for this job on every fetch attempt in this run of the routine. Main unchanged at `0e3294e` since 12-09. **Flagged for a human:** the `rocm10` job's log should be checked directly in the GitHub Actions UI (web log viewer sometimes succeeds when the REST logs-download endpoint 404s on a very recently completed job, or the blob may simply be gone) to determine the real failure signature; since `rocm10` is out-of-scope informational-only, this does not block the day's 3/3 coverage but should not be left unclassified indefinitely if it recurs.

---

## 2026-12-16

**Cause:** `unclassified` — the out-of-scope `test-pixi-amd (openfold3-rocm10)` leg concluded `cancelled`, hitting its `timeout-minutes: 60` cap mid-pytest-suite with no matching failure signature in the log. All three tracked jobs (both Brev CUDA legs, AMD `rocm7`) passed clean.

- **Run ID:** [49709043073](https://github.com/aqlaboratory/openfold-3/actions/runs/49709043073) (run #459, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `c47466664cd360886525215fcd6156072ae0a50a` (merge PR #541 "CI: For docker CPU tests, use image locally" — first change since `0e3294e`, 12-09 through 12-15)

### Cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (out-of-scope leg) | 153146773114 | 04:08:00–05:08:21 (60m21s, ≥ 60m cap; "Run integration test" step) | **CANCELLED** — ran to its `timeout-minutes: 60` cap (`.github/workflows/ci-integration-test-pixi-amd-reusable.yml:30`). All MSA-suite `test_inference_writes_outputs[msa-*]` cases completed with a `PASSED` verdict well before the hang (last at 05:05:46.58, test `test_kernels.py`/`test_heads.py` suite). Log then shows only `Using default model settings for of3_all_atom` and goes silent for 2m27s before `##[error]The operation was canceled.` at 05:08:13 — no further pytest output, no test name printed for whatever was running when the cap hit. No `InsufficientInstanceCapacity` (`aws-capacity`), no CUDA-busy message (`gpu-unavailable`), job was never stuck `QUEUED` (`runner-offline`), no literal `TimeoutError: MSA server` or unresolved `test_inference_writes_outputs[msa-...]` case (`msa-hang` — shape resembles it but the required log text is absent), no checkpoint/pickle error (`parameter-cache`), no build/push failure (`build-push`), and no pytest `FAILED` line (`code` — can't apply to a cancelled, non-failed job). Classified `unclassified` per this log's rule. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | **success** | 153124749043 | 7m48s (03:19:41–03:27:29) |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | **success** | 153124748928 | 7m49s (03:19:41–03:27:30) |
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 153128443477 | 29m28s (03:27:30–03:56:58) |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 153128452175 | 28m01s (03:27:31–03:55:32) |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | **success** | 153141772023 | 7m43s (03:57:00–04:04:43) |
| `test-pixi-cuda-brev (openfold3-cuda13) / stop-brev-runner` | **success** | 153141146992 | 7m38s (03:55:35–04:03:13) |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 153124748539 | 48m17s (03:19:41–04:07:58) |

### Assessment

All three tracked jobs ran clean on the first main-branch change since 12-09 (PR #541, a docker-CPU-test-image-loading change with no bearing on the GPU integration jobs tracked here) — no code-regression signal. Both `stop-brev-runner` cleanup jobs succeeded on both legs, no orphaned-Brev-instance risk. The only incident tonight is the out-of-scope `rocm10` leg grazing its 60-minute cap with no diagnostic signature — this is a new shape for this leg (prior `rocm10` incidents in this log were `aws-capacity`, `runner-offline`, or `unclassified (log unavailable)`; tonight the log was fully available but simply doesn't name what was running when time ran out). **Flagged for a human:** check whether the `rocm10` suite's typical runtime has crept close to 60 minutes on its own (in which case the cap may need raising) or whether something genuinely hung after the last `PASSED`; the GitHub Actions web log viewer or a `workflow_dispatch` re-run with verbose pytest output would help confirm which.

## 2026-12-17

**Cause:** `unclassified` — the out-of-scope `test-pixi-amd (openfold3-rocm10)` leg concluded `cancelled`, hitting its `timeout-minutes: 60` cap mid-run for the second consecutive night, with no matching failure signature in the log. All three tracked jobs (both Brev CUDA legs, AMD `rocm7`) passed clean.

- **Run ID:** [49966591310](https://github.com/aqlaboratory/openfold-3/actions/runs/49966591310) (run #461, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `c47466664cd360886525215fcd6156072ae0a50a` (unchanged since 12-16)

### Cancelled jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (out-of-scope leg) | 154039213028 | 04:14:40–05:15:01 (60m21s, ≥ 60m cap; "Run integration test" step) | **CANCELLED** — ran to its `timeout-minutes: 60` cap (`.github/workflows/ci-integration-test-pixi-amd-reusable.yml:30`). Last pytest line before the cancel is a plain `PASSED` at 05:14:46 (kernel-comparison suite), not an unresolved `test_inference_writes_outputs[msa-...]` case, and no `TimeoutError: MSA server` text is present, so `msa-hang` does not match despite the superficial shape (cancelled at cap, no verdict after). No `InsufficientInstanceCapacity` (`aws-capacity`), no CUDA-busy message (`gpu-unavailable`), job was never stuck `QUEUED` (`runner-offline`), no checkpoint/pickle error (`parameter-cache`), no build/push failure (`build-push`), no pytest `FAILED` line (`code` — can't apply to a cancelled, non-failed job). Classified `unclassified` per this log's rule. |

### Passing jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | **success** | 154014398383 | 6m18s (03:19:06–03:25:24) |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | **success** | 154014398309 | 6m40s (03:19:05–03:25:45) |
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 154017421936 | 49m17s (03:25:25–04:14:42) |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 154017590380 | 43m08s (03:25:46–04:08:54) |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | **success** | 154039239651 | 6m03s (04:14:44–04:20:47) |
| `test-pixi-cuda-brev (openfold3-cuda13) / stop-brev-runner` | **success** | 154036635094 | 6m08s (04:09:02–04:15:10) |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 154014397932 | 55m33s (03:19:05–04:14:38) |

### Assessment

All three tracked jobs ran clean, main unchanged at `c474666` since 12-16 — no code-regression signal. Both `stop-brev-runner` cleanup jobs succeeded on both legs, no orphaned-Brev-instance risk. The only incident tonight is the out-of-scope `rocm10` leg again grazing its 60-minute cap with no diagnostic signature, now for a second consecutive night (first on 12-16). **Flagged for a human:** this is no longer a one-off — check whether the `rocm10` suite's typical runtime has crept close to 60 minutes on its own (in which case the cap may need raising) or whether something is genuinely hanging after the last `PASSED` on both nights.

## 2026-12-18

**Cause:** `code` — the external ColabFold MSA server (`api.colabfold.com`) timed out on the read for the first MSA-dependent test, surfacing as `requests.exceptions.ConnectionError`/`ReadTimeoutError`, on **all four** GPU legs: both tracked Brev CUDA legs, tracked AMD `rocm7`, and the out-of-scope `rocm10` informational leg. 0/3 tracked jobs passed.

- **Run ID:** [50216367734](https://github.com/aqlaboratory/openfold-3/actions/runs/50216367734) (run #463, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `9cfcd359` (merge PR #543 "feat/skip-existing-per-seed", changed since `c474666`, 12-16/12-17)

### Failed jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | 154872960830 | 03:20:18–03:42:39 (22m21s; "Run integration test" step) | **FAILED** — single test failure: `FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` No `InsufficientInstanceCapacity` (`aws-capacity`), no CUDA-busy message (`gpu-unavailable`), never stuck `QUEUED` (`runner-offline`), job concluded `failure` not `cancelled` and the literal text `TimeoutError: MSA server` is absent (`msa-hang` does not match despite the superficial MSA-timeout shape), no checkpoint/pickle error (`parameter-cache`), no build/push failure (`build-push`). Matches `code`: a pytest `FAILED` line naming a test with an exception (`requests.exceptions.ConnectionError`) from library code. |
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | 154875184281 | 03:25:23–04:03:33 (38m10s; "Run integration test" step) | **FAILED** — four `FAILED` verdicts in this worker's short test summary, all the same root cause cascading through every remaining MSA-dependent test: `test_inference_writes_outputs[msa-no_templates-ubiquitin]`, `test_inference_writes_outputs[msa-templates-ubiquitin]`, `test_inference_writes_outputs[msa-templates-query_single_protein_single_ligand]`, `test_pocket_constraint_localizes_ligand` — each `- requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` Same signature-table elimination as above; classified `code`. |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | 154875228826 | 03:25:29–04:01:41 (36m12s; "Run integration test" step) | **FAILED** — three `FAILED` verdicts, same cascade: `test_inference_writes_outputs[msa-no_templates-ubiquitin]`, `test_inference_writes_outputs[msa-templates-ubiquitin]`, `test_pocket_constraint_localizes_ligand` — each `- requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` Classified `code`. |
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (out-of-scope leg) | 154882339105 | 03:42:41–04:05:55 (23m14s; "Run integration test" step) | **FAILED** — same single-test signature as `rocm7`: `FAILED openfold3/tests/inference/test_inference_full.py::test_inference_writes_outputs[msa-no_templates-ubiquitin] - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` Classified `code`. |

### Passing / clean jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | **success** | 154872960454 | 5m04s (03:20:18–03:25:22) |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | **success** | 154872960806 | 4m49s (03:20:39–03:25:28) |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | **success** | 154890737916 | 11m14s (04:03:40–04:14:54) |
| `test-pixi-cuda-brev (openfold3-cuda13) / stop-brev-runner` | **success** | 154889984738 | 6m19s (04:01:48–04:08:07) |

### Assessment

All four GPU legs failed on the exact same external dependency — an `api.colabfold.com` read timeout on the first MSA-dependent test of the night (03:38–04:06 UTC window across the legs, since the AMD legs ran the suite sequentially on the shared box). This is not a `runner-offline`/`aws-capacity`/`gpu-unavailable` pattern (all four runners/instances started and built cleanly; the failure is purely in an outbound HTTPS call to the external ColabFold service) and does not resemble `msa-hang` (no job was cancelled at a timeout cap — every job reached a normal pytest exit with a `FAILED` short-test-summary line). Main changed since 12-17 (PR #543, "skip-existing-per-seed"), but none of the failing tests exercise that change, and the identical external-timeout signature across four independent runners/instances points to a transient outage or rate-limit on the ColabFold MSA server rather than a code regression. Both `stop-brev-runner` cleanup jobs still succeeded cleanly on both legs — no cleanup failure, no orphaned-Brev-instance risk. **Flagged for a human:** check whether `api.colabfold.com` had a known outage/degradation window around 2026-12-18 03:38–04:06 UTC; if it's healthy now this most likely just needs a re-run, not a code fix.

## 2026-12-19

**Cause:** `code` — the external ColabFold MSA server (`api.colabfold.com`) timed out on the read for a pocket-constraint test, surfacing as `requests.exceptions.ConnectionError`/`ReadTimeoutError`, isolated to the out-of-scope `rocm10` informational leg. All three tracked jobs passed.

- **Run ID:** [50436893911](https://github.com/aqlaboratory/openfold-3/actions/runs/50436893911) (run #465, primary nightly, schedule `17 3 * * *`)
- **Branch:** main @ `398ecac6` (merge PR #544 "fix: ignore masked padding tokens in sample ranking chain metrics" and PR #548 markdown-formatting housekeeping, changed since `9cfcd359`, 12-18)

### Failed jobs

| Job | Job ID | Time | Notes |
|-----|--------|------|-------|
| `test-pixi-amd (openfold3-rocm10) / test-openfold-docker-pixi-amd` (out-of-scope leg) | 155641779364 | 04:18:12–05:06:39 (48m27s; "Run integration test" step) | **FAILED** — single test failure: `FAILED openfold3/tests/inference/test_pocket_constraints.py::test_pocket_constraint_localizes_ligand - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` No `InsufficientInstanceCapacity` (`aws-capacity`), no CUDA-busy message (`gpu-unavailable`), never stuck `QUEUED` (`runner-offline`), job concluded `failure` not `cancelled` and the literal text `TimeoutError: MSA server` is absent (`msa-hang` does not match), no checkpoint/pickle error (`parameter-cache`), no build/push failure (`build-push`; the earlier `ERROR: failed to configure registry cache importer ... not found` during image build was a cache-miss warning on a cache-only step that still concluded `success`, not a step failure). Matches `code`: a pytest `FAILED` line naming a test with an exception (`requests.exceptions.ConnectionError`) from library code. |

### Passing / clean jobs

| Job | Status | Job ID | Duration |
|-----|--------|--------|----------|
| `test-pixi-cuda-brev (openfold3-cuda12) / start-brev-runner` | **success** | 155623588302 | 7m25s (03:19:39–03:27:04) |
| `test-pixi-cuda-brev (openfold3-cuda13) / start-brev-runner` | **success** | 155623588796 | 7m00s (03:19:40–03:26:40) |
| `test-pixi-cuda-brev (openfold3-cuda12) / test-openfold-docker-pixi` | **success** | 155626053338 | 35m26s (03:27:06–04:02:32) |
| `test-pixi-cuda-brev (openfold3-cuda13) / test-openfold-docker-pixi` | **success** | 155625928667 | 33m27s (03:26:42–04:00:09) |
| `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` | **success** | 155636882162 | 6m56s (04:02:39–04:09:35) |
| `test-pixi-cuda-brev (openfold3-cuda13) / stop-brev-runner` | **success** | 155636119861 | 7m23s (04:00:15–04:07:38) |
| `test-pixi-amd (openfold3-rocm7) / test-openfold-docker-pixi-amd` | **success** | 155623588566 | 58m36s (03:19:34–04:18:10) |

### Assessment

All three tracked jobs ran clean on main @ `398ecac6` (merge PR #544, PR #548, changed since 12-18's `9cfcd359`) — neither merged change touches MSA-server or AMD-runner code paths, consistent with the clean result. Both `stop-brev-runner` cleanup jobs succeeded on both legs, no cleanup failure, no orphaned-Brev-instance risk. The only incident tonight is the out-of-scope `rocm10` leg failing on the same external ColabFold read-timeout signature seen across all four legs on 12-18 — this time isolated to `rocm10` alone (the tracked `rocm7` leg on the same physical AMD box ran first, 03:19:34–04:18:10, and passed clean; `rocm10` started after at 04:18:12 and hit the timeout), so this reads as a point-in-time MSA-server hiccup rather than a repeat systemic outage. **Flagged for a human:** second ColabFold read-timeout incident in two nights (12-18: all four legs; 12-19: `rocm10` only) — worth checking whether `api.colabfold.com` has had degraded service this week.
