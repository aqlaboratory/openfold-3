# Weekly CI Summary

## Week of 2026-12-15 – 2026-12-21

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current three-job scope (`test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`). No off-schedule `workflow_dispatch` runs this week.

### Days with coverage < full in-scope job count

1 of 7 days — 12-18; the other six (12-15, 12-16, 12-17, 12-19, 12-20, 12-21) were fully clean for the three tracked jobs.

| Date | Primary (03:2x UTC cron) | Secondary (04:2x UTC cron) |
|---|---|---|
| 2026-12-15 | 3/3 | SKIP (expected) |
| 2026-12-16 | 3/3 | SKIP (expected) |
| 2026-12-17 | 3/3 | SKIP (expected) |
| 2026-12-18 | 0/3 | SKIP (expected) |
| 2026-12-19 | 3/3 | SKIP (expected) |
| 2026-12-20 | 3/3 | SKIP (expected) |
| 2026-12-21 | 3/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `code` | 5 | 12-18 primary ([50216367734](https://github.com/aqlaboratory/openfold-3/actions/runs/50216367734)): all three tracked jobs (`cuda12`, `cuda13`, `rocm7`) plus the out-of-scope `rocm10` leg independently failed on the same external ColabFold MSA-server read-timeout (`requests.exceptions.ConnectionError` against `api.colabfold.com`) — 4 occurrences in one run. 12-19 primary ([50436893911](https://github.com/aqlaboratory/openfold-3/actions/runs/50436893911)): out-of-scope `rocm10` leg hit the same ColabFold read-timeout signature in isolation, 1 occurrence, while all three tracked jobs ran clean. |
| `unclassified` | 2 | 12-16 primary ([49709043073](https://github.com/aqlaboratory/openfold-3/actions/runs/49709043073)) and 12-17 primary ([49966591310](https://github.com/aqlaboratory/openfold-3/actions/runs/49966591310)): out-of-scope `rocm10` leg `CANCELLED` both nights at its `timeout-minutes: 60` cap mid-suite with no diagnostic signature in the log (not `aws-capacity`, `gpu-unavailable`, `runner-offline`, or `msa-hang` — all pytest cases up to the hang point completed with a verdict). Two consecutive nights, then resolved (12-18 onward: no further cap hits). |

**Most frequent class: `code` (5 of 7 non-passes this week), entirely from one clustered external ColabFold MSA-server outage that hit all four GPU legs simultaneously on 12-18 and recurred on the out-of-scope `rocm10` leg alone on 12-19 — confirmed external since the three tracked jobs recovered cleanly the very next night (12-19) with main unchanged, and `rocm10` itself recovered clean by 12-20.** The `unclassified` `rocm10`-timeout-cap signature (2 of 7) was a short two-night streak (12-16, 12-17) that did not recur for the rest of the week. No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, or `build-push` occurrences this week.

### Cleanup failures this week

**0** — both `stop-brev-runner` cleanup jobs (`cuda12`, `cuda13`) succeeded clean every night this week, including on 12-18 when the sibling test jobs on both legs failed. No orphaned-Brev-instance risk flagged this week.

### `test-pixi-amd (openfold3-rocm10)` (informational leg) pass/fail record this week

**3 passed, 2 cancelled, 2 failed** (not in N/3; informational only) — PASSED 12-15, CANCELLED 12-16 (`unclassified`, 60-minute timeout cap), CANCELLED 12-17 (`unclassified`, same cap again), FAILED 12-18 (`code`, ColabFold outage, same incident as the three tracked jobs that night), FAILED 12-19 (`code`, ColabFold, isolated to this leg), PASSED 12-20, PASSED 12-21.

### Consecutive non-pass streak per job (as of 2026-12-21)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda-brev (openfold3-cuda12)` | **0 — currently passing** | Passed 12-15, 12-16, 12-17, failed 12-18 (`code`, ColabFold outage), then clean every night since — 3 consecutive clean nights (12-19 through 12-21). |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | Same pattern as `cuda12`: clean 12-15 through 12-17, failed 12-18 (`code`, same ColabFold outage), then clean 12-19 through 12-21 — 3 consecutive clean nights. |
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Same pattern again: clean 12-15 through 12-17, failed 12-18 (`code`, same ColabFold outage), then clean 12-19 through 12-21 — 3 consecutive clean nights. |

**Headline: a quiet week overall — only one non-clean night (12-18) out of seven, and it was a single clustered external ColabFold MSA-server outage that hit all three tracked jobs plus the out-of-scope `rocm10` leg simultaneously, not a code regression (confirmed by the clean recovery the very next night on the same unchanged commit).** The week's other notable pattern was `rocm10` hitting its 60-minute timeout cap on two consecutive nights (12-16, 12-17) with no diagnostic signature in the log — flagged at the time for a human to check whether the AMD box's full `rocm10` suite now routinely runs long enough to graze the cap — but this did not recur for the remaining five nights of the week (12-18 through 12-21 all completed `rocm10` well inside the cap, whether passing or failing on the ColabFold signature). Both `stop-brev-runner` cleanup jobs stayed clean all seven nights, including on 12-18's failure night, so there is no cleanup/orphaned-instance concern to flag this week. **Flagged for a human, carried over:** confirm whether `api.colabfold.com` had a known outage/degradation window around 2026-12-18 03:38–04:06 UTC (and again briefly on 12-19 for the `rocm10` leg alone), and whether the 12-16/12-17 `rocm10` timeout-cap streak needs the job's `timeout-minutes` raised or is just normal variance that happened to graze the cap twice.

### Data-source notes

- Built from `daily-status.md` entries for 2026-12-15 through 2026-12-21, all previously scanned and classified; today's (12-21) entries were fetched live for this scan.
- Direct read of the `RUN_NIGHTLY`/`NIGHTLY_CRON` repo variables via `gh api repos/.../actions/variables` remains blocked by this session's proxy allowlist ("Access to this GitHub Actions path is not permitted through this proxy") — the primary/secondary slot call for each night rests on observed job states (SKIPPED vs. executed), not on reading the vars directly; confirmed fresh again tonight, consistent with every prior night.

### Brev vs. AWS retirement — already closed out

No new action needed this week; unchanged from prior weeks' summaries (see 10-28 weekly summary for the original retirement decision).

---


## Week of 2026-12-08 – 2026-12-14

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current three-job scope (`test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`). No off-schedule `workflow_dispatch` runs this week.

### Days with coverage < full in-scope job count

3 of 7 days — 12-08, 12-10, 12-11; the other four (12-09, 12-12, 12-13, 12-14) were fully clean for the three tracked jobs.

| Date | Primary (03:2x UTC cron) | Secondary (04:2x UTC cron) |
|---|---|---|
| 2026-12-08 | 1/3 | SKIP (expected) |
| 2026-12-09 | 3/3 | SKIP (expected) |
| 2026-12-10 | 0/3 | SKIP (expected) |
| 2026-12-11 | 2/3 | SKIP (expected) |
| 2026-12-12 | 3/3 | SKIP (expected) |
| 2026-12-13 | 3/3 | SKIP (expected) |
| 2026-12-14 | 3/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `unclassified` | 6 | 12-08 primary ([47978193416](https://github.com/aqlaboratory/openfold-3/actions/runs/47978193416)): `cuda12` and `cuda13` both failed `start-brev-runner` on the Brev-runner-registration-timeout signature (instances created/ready, never registered as GH Actions runners). 12-09 primary ([48220874787](https://github.com/aqlaboratory/openfold-3/actions/runs/48220874787)): `cuda12 / stop-brev-runner` cleanup failure, `Brev instances were not deleted: runner-ltg7hmlf` (Bad Request on delete). 12-11 primary ([48705826241](https://github.com/aqlaboratory/openfold-3/actions/runs/48705826241)): `cuda12` failed `start-brev-runner` on the same registration-timeout signature (instance `runner-lziga6uw`), plus its `stop-brev-runner` cleanup failed as a downstream consequence (`Bad Request`). 12-12 primary ([48924997451](https://github.com/aqlaboratory/openfold-3/actions/runs/48924997451)): out-of-scope `rocm10` leg failed but its log returned HTTP 404 `BlobNotFound` on every fetch attempt — `unclassified (log unavailable)`. |
| `code` | 5 | 12-09 primary: out-of-scope `rocm10` leg hit a ColabFold MSA-server read-timeout (`test_pocket_constraint_localizes_ligand`). 12-10 primary ([48464415390](https://github.com/aqlaboratory/openfold-3/actions/runs/48464415390)): all three tracked jobs (`cuda12`, `cuda13`, `rocm7`) independently failed on the same external ColabFold outage (`requests.exceptions.ConnectionError` / read timed out against `api.colabfold.com`), plus the out-of-scope `rocm10` leg on the identical signature — 4 occurrences in one run. |

**Most frequent class: `unclassified` (6 of 11 non-passes this week), driven by a recurring Brev-runner-registration-timeout signature that hit `cuda12` twice (12-08, 12-11) and `cuda13` once (12-08), plus two Brev cleanup (`stop-brev-runner`) failures and one log-unavailable `rocm10` case.** `code` (5 of 11) was entirely one clustered external ColabFold MSA-server outage on 12-09/12-10 that hit every leg simultaneously on 12-10 — confirmed external since it recovered cleanly the next night with main unchanged. No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, or `build-push` occurrences this week.

### Cleanup failures this week

**2** — `test-pixi-cuda-brev (openfold3-cuda12) / stop-brev-runner` on 12-09 and again on 12-11, both `unclassified` (`Brev instances were not deleted` / `Bad Request` on `brev delete`), both downstream consequences of the same leg's registration-timeout failure that night. Both nights' Brev instances (`runner-ltg7hmlf`, `runner-lziga6uw`) were flagged for a human to confirm teardown and check for ongoing billing.

### `test-pixi-amd (openfold3-rocm10)` (informational leg) pass/fail record this week

**4 passed, 3 failed** (not in N/3; informational only) — FAILED 12-08 (ColabFold-outage `code`, see `test-failures.md`), FAILED 12-09 (`code`, ColabFold), FAILED 12-10 (`code`, same outage as tracked jobs), PASSED 12-11, FAILED 12-12 (`unclassified (log unavailable)`), PASSED 12-13, PASSED 12-14.

### Consecutive non-pass streak per job (as of 2026-12-14)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda-brev (openfold3-cuda12)` | **0 — currently passing** | Failed 12-08 (`unclassified`, Brev registration timeout), passed 12-09, failed 12-10 (`code`, ColabFold), failed 12-11 (`unclassified`, Brev registration timeout again, different instance), then clean every night since — 3 consecutive clean nights (12-12 through 12-14). |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | Failed 12-08 (same `unclassified` signature as `cuda12` that night), passed 12-09, failed 12-10 (`code`, ColabFold), then clean every night since — 4 consecutive clean nights (12-11 through 12-14). |
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Passed 12-08, passed 12-09, failed 12-10 (`code`, ColabFold outage), then clean every night since — 4 consecutive clean nights (12-11 through 12-14). |

**Headline: a mixed week — three non-clean nights (12-08, 12-10, 12-11), but four consecutive clean nights to close it out (12-11's `cuda12` failure aside, 12-12 through 12-14 were fully clean on all three tracked jobs, both cleanup jobs, and `rocm10`).** The week opened with the Brev-runner-registration-timeout signature hitting both Brev legs simultaneously on 12-08 (a continuation of a pattern first seen 12-06), recovered clean on 12-09, then an external ColabFold MSA-server outage took out every tracked job plus `rocm10` on 12-10 (confirmed external — recovered cleanly the next night with main unchanged), and the registration-timeout signature recurred once more on 12-11 (`cuda12` only, with a downstream cleanup failure). No recurrence of either signature in the final three nights. **Flagged for a human, carried over from daily entries:** confirm whether the two Brev instances left by failed `stop-brev-runner` calls this week (`runner-ltg7hmlf` 12-09, `runner-lziga6uw` 12-11) were actually torn down and aren't still billing, and whether the intermittent Brev-runner-registration-timeout issue (now recurring across 12-06–12-08 and 12-11) has a known root cause yet.

### Data-source notes

- Built from `daily-status.md` entries for 2026-12-08 through 2026-12-14, all previously scanned and classified; today's (12-14) entries were fetched live for this scan.
- Direct read of the `RUN_NIGHTLY`/`NIGHTLY_CRON` repo variables via `gh api repos/.../actions/variables` remains blocked by this session's proxy allowlist ("Access to this GitHub Actions path is not permitted through this proxy") — the primary/secondary slot call for each night rests on observed job states (SKIPPED vs. executed), not on reading the vars directly; confirmed fresh again tonight, consistent with every prior night.

### Brev vs. AWS retirement — already closed out

No new action needed this week; unchanged from prior weeks' summaries (see 10-28 weekly summary for the original retirement decision).

---


## Week of 2026-12-01 – 2026-12-07

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current three-job scope (`test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`). Three off-schedule `workflow_dispatch` runs this week, all on 12-03, all triggered by `jandom` on branch `jandom/2026-08/ci/run-full-coverage-with-gpu-tests`: 11:23 UTC ([47095417566](https://github.com/aqlaboratory/openfold-3/actions/runs/47095417566), `failure`), 13:21 UTC ([47114787975](https://github.com/aqlaboratory/openfold-3/actions/runs/47114787975), `failure`), 15:02 UTC ([47133651983](https://github.com/aqlaboratory/openfold-3/actions/runs/47133651983), `success`) — not counted in the daily coverage lines below. These predate this week's daily scans and were not classified job-by-job in `test-failures.md`; noted here for completeness only.

### Days with coverage < full in-scope job count

3 of 7 days — 12-01, 12-06, 12-07; the other four (12-02, 12-03, 12-04, 12-05) were fully clean for the three tracked jobs.

| Date | Primary (03:2x UTC cron) | Secondary (04:2x UTC cron) |
|---|---|---|
| 2026-12-01 | 0/3 | SKIP (expected) |
| 2026-12-02 | 3/3 | SKIP (expected) |
| 2026-12-03 | 3/3 | SKIP (expected) |
| 2026-12-04 | 3/3 | SKIP (expected) |
| 2026-12-05 | 3/3 | SKIP (expected) |
| 2026-12-06 | 2/3 | SKIP (expected) |
| 2026-12-07 | 2/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `code` | 3 | 12-01 primary ([46569011022](https://github.com/aqlaboratory/openfold-3/actions/runs/46569011022)): all three tracked jobs (`test-pixi-cuda-brev` cuda12/cuda13, `test-pixi-amd` rocm7) independently failed the identical pytest case `test_inference_writes_outputs[msa-no_templates-ubiquitin]` on a `requests.exceptions.ConnectionError`/`ReadTimeoutError` against `api.colabfold.com` after 6 retries each — an external ColabFold MSA-server timeout, not an OF3 regression, but still classifies `code` per this log's rule that a pytest `FAILED` line naming a test with a library-level exception qualifies regardless of whether the trigger is an external API. Brev provisioning itself succeeded cleanly that night. |
| `unclassified` | 2 | 12-06 primary ([47602881548](https://github.com/aqlaboratory/openfold-3/actions/runs/47602881548)) and 12-07 primary ([47742169828](https://github.com/aqlaboratory/openfold-3/actions/runs/47742169828)): `test-pixi-cuda-brev (openfold3-cuda12)` failed at `start-brev-runner` both nights with the same new signature — Brev created the instance and reported it ready (`runner-b4iycu1c` on 12-06, `runner-gmkkez6t` on 12-07), but the instance never registered as a GitHub Actions runner within the action's ~20-minute wait window. Neither night matches `aws-capacity` (no `InsufficientInstanceCapacity`) or `gpu-unavailable` (no CUDA-device-busy message), so both stay `unclassified` rather than moving to `aws-outage-failures.md`. |

**Most frequent class: `code` (3 of 5 non-passes this week), all from a single clustered incident on 12-01 where all three tracked jobs hit the same external `api.colabfold.com` timeout the same night.** The `unclassified` Brev-runner-registration-timeout signature (2 of 5) is the more concerning pattern going into next week, since it has now repeated on consecutive nights (12-06, 12-07) on the same job, unlike the one-night `code` cluster. No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, or `build-push` occurrences this week.

### Consecutive non-pass streak per job (as of 2026-12-07)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda-brev (openfold3-cuda12)` | **2 — currently failing** | Failed 12-01 (`code`, ColabFold timeout), clean 12-02 through 12-05, then failed 12-06 and 12-07 on the new Brev-runner-registration-timeout signature (`unclassified`) — 2 consecutive non-pass nights and counting. |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | Failed 12-01 (same `code`/ColabFold timeout, independent of cuda12's), then clean every night since — 6 consecutive clean nights (12-02 through 12-07). |
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Failed 12-01 (same `code`/ColabFold timeout), then clean every night since — 6 consecutive clean nights (12-02 through 12-07). |

**Headline: a much quieter week than 11-24–11-30 — only 3 of 7 nights non-clean, versus 5 of 7 the prior week — but a new, still-open Brev issue emerged in its final two nights.** The week opened with a single fully-dark night (12-01: 0/3, all three legs hitting the same external ColabFold MSA-server timeout simultaneously — an external-service flake, not a regression, confirmed by the clean recovery the very next night on the same unchanged commit). Four clean nights followed (12-02 through 12-05). Then, starting 12-06, `test-pixi-cuda-brev (openfold3-cuda12)` began failing on a signature not seen anywhere earlier in this log: Brev provisions the instance successfully and marks it ready, but the instance never shows up to GitHub as a registered self-hosted runner, so the job times out waiting. This has now repeated on a second consecutive night (12-07) with a different instance ID each time, ruling out a single bad instance. **Flagged for a human:** the Brev/OMSF-Brev account owner should check the `runner-gmkkez6t` and `runner-b4iycu1c` instances' own boot/runner-agent logs (not visible through the GitHub Actions API) to find why the runner-registration step isn't completing — and separately confirm both instances were actually torn down, since `stop-brev-runner`'s `brev delete` call returned `Bad Request` on both nights and may be leaving them running and billing.

### Brev vs. AWS retirement — already closed out

No new action needed this week; unchanged from prior weeks' summaries (see 10-28 weekly summary for the original retirement decision).

### Data-source notes

- Built from `daily-status.md` entries for 2026-12-01 through 2026-12-07; today's entries (run #438/#439, 12-07) were fetched live for this scan.
- This session's `gh auth status` reported the `GH_TOKEN` as invalid ("The token in GH_TOKEN is invalid."), and `gh` itself refused to authenticate; all GitHub API access this week was done directly via `curl` against `api.github.com` with `Authorization: Bearer $GH_TOKEN`, which worked without issue (same underlying token, just not accepted by the `gh` CLI's own login check in this environment).
- The three 12-03 `workflow_dispatch` runs noted above were not individually fetched job-by-job for this summary; their job logs were not reviewed, so no failure class is assigned to them here.

---

## Week of 2026-11-24 – 2026-11-30

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current three-job scope (`test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`) — unchanged since PR #493 retired the AWS `test-pixi-cuda` jobs on 10-28. One off-schedule `workflow_dispatch` run this week: 11-27 at 15:24 UTC ([46024657547](https://github.com/aqlaboratory/openfold-3/actions/runs/46024657547), triggered by `jandom`, main still at `24a7871`) — not counted in the daily coverage lines below, noted for context only in `test-failures.md`.

### Days with coverage < full in-scope job count

5 of 7 days — 11-24, 11-27, 11-28, 11-29, 11-30; the other two (11-25, 11-26) were fully clean.

| Date | Primary (03:17–03:25 UTC cron) | Secondary (04:17–04:23 UTC cron) |
|---|---|---|
| 2026-11-24 | 0/3 | SKIP (expected) |
| 2026-11-25 | 3/3 | SKIP (expected) |
| 2026-11-26 | 3/3 | SKIP (expected) |
| 2026-11-27 | 1/3 | SKIP (expected) |
| 2026-11-28 | 1/3 | SKIP (expected) |
| 2026-11-29 | 1/3 | SKIP (expected) |
| 2026-11-30 | 1/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `unclassified` | 11 | 11-24 primary ([45319089243](https://github.com/aqlaboratory/openfold-3/actions/runs/45319089243)): `test-pixi-cuda-brev (openfold3-cuda12)` and `(openfold3-cuda13)` both failed `start-brev-runner`'s "Create Brev runner" step within 5s of each other on `instance ... failed: internal server error` from the Brev control-plane API (a message not seen before in this log); `test-pixi-amd (openfold3-rocm7)` was cancelled at its `timeout-minutes: 60` cap mid "Run integration test", last completed case `test_shape_large_eval[dtype=torch.float32]` (**PASSED**, not MSA-related) — none match `aws-capacity` (`InsufficientInstanceCapacity`, absent) or `msa-hang`. 11-27 primary ([45933775173](https://github.com/aqlaboratory/openfold-3/actions/runs/45933775173)): cuda13 failed `start-brev-runner` on a new message, `instance ... failed: build failed`; cuda12's instance provisioned but the job was cancelled ~24s after cuda13's failure with no fail-fast/concurrency mechanism found to explain it — recorded as `manual` by elimination. 11-28 ([46102465817](https://github.com/aqlaboratory/openfold-3/actions/runs/46102465817)), 11-29 ([46220054398](https://github.com/aqlaboratory/openfold-3/actions/runs/46220054398)), and 11-30 ([46346914830](https://github.com/aqlaboratory/openfold-3/actions/runs/46346914830)) primaries: both cuda12 and cuda13 failed `start-brev-runner` on the identical `instance ... failed: build failed` message every night, each on its own distinct Brev instance ID. None of the 11 non-passes this week match any defined AWS/GPU/MSA signature. |

**Most frequent class: `unclassified` — the only class observed this week (11 of 11 non-passes), dominated by one ongoing incident (the Brev `instance ... failed: build failed` signature, 7 of the 11 occurrences, 11-27 through 11-30) plus one earlier and apparently unrelated Brev control-plane "internal server error" incident (11-24) and one plain AMD job-timeout cancellation (11-24).** No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, or `code` occurrences this week.

### Consecutive non-pass streak per job (as of 2026-11-30)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda-brev (openfold3-cuda12)` | **4 — currently failing** | Failed 11-24 (Brev control-plane "internal server error"), clean 11-25/11-26, then non-pass every night 11-27 (cancelled, manual-by-elimination) through 11-30 (failed, "build failed" ×3) — 4 consecutive non-pass nights and counting. |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **4 — currently failing** | Failed 11-24 (same Brev "internal server error", within 5s of cuda12's), clean 11-25/11-26, then failed every night 11-27 through 11-30 on the "build failed" signature — 4 consecutive non-pass nights and counting. |
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Cancelled 11-24 at the 60-minute job-timeout cap, then clean every night since — 6 consecutive clean nights (11-25 through 11-30). |

**Headline: the worst week on record for this log's three-job scope — 5 of 7 nights non-clean, and an unresolved Brev provisioning incident now 4 nights deep and still active at week's end.** The week opened with a fully dark night (11-24: 0/3 — both Brev CUDA legs down to a one-off "internal server error", AMD cancelled at its own timeout cap, no shared cause found), recovered for two clean nights (11-25, 11-26), then settled into a new and still-unresolved pattern starting 11-27: a Brev-side `instance ... failed: build failed` error that has now taken out at least one CUDA leg every single night since, both legs on three of the last four nights (11-28 through 11-30). This does not match any tracked AWS-capacity or GPU-unavailable signature in `aws-outage-failures.md`, so it stays `unclassified` there too, but the persistence (7 failed legs across 4 consecutive scheduled nights, plus the 11-27 manual dispatch hitting it a second time the same day) argues this is an active upstream Brev fault, not transient flakiness. The AMD `rocm7` leg, by contrast, has been clean for 6 straight nights since its 11-24 timeout cancellation. **This is the sharpest open issue this log has flagged for a human to date — the Brev/OMSF-Brev account owner should be engaged directly about the `g5.4xlarge`/`g6.4xlarge` instance build pipeline.**

### Brev vs. AWS retirement — already closed out

No new action needed this week. As reported in the 10-28 weekly summary, the formal two-week Brev-vs-AWS comparison found Brev at 95.5% post-fix pass rate, clearing the monitoring brief's 95% bar, and PR #493 "Remove aws GPU workflows" (Jennifer Wei) merged 2026-10-28, retiring the AWS `test-pixi-cuda` jobs outright. The three-job scope has held for all 7 nights this week, but this week's results (see above) are the first since that retirement to raise a question about Brev's own reliability as the sole CUDA provider — worth revisiting if the "build failed" incident continues into next week.

### Data-source notes

- Built from `daily-status.md` entries for 2026-11-24 through 2026-11-30; today's entries (run #423/#424, 11-30) were fetched live for this scan.
- This session's `gh` CLI reported `gh auth status` as an invalid `GH_TOKEN` ("The token in GH_TOKEN is invalid."), but `gh run list`/`gh run view`/`gh api .../actions/jobs/<id>/logs` all succeeded regardless (served through this environment's proxy) and were used directly this week.
- `GET /repos/aqlaboratory/openfold-3/actions/variables` returned `403 Access to this GitHub Actions path is not permitted through this proxy` this week, same limitation noted in prior weeks; `NIGHTLY_CRON`/`RUN_NIGHTLY` continue to be inferred from the workflow's `if:` guard (confirmed against `main`'s `.github/workflows/integration-test.yml`) and each run's observed `github.event.schedule`, not read from the live variables API.

---

## Week of 2026-11-17 – 2026-11-23

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current three-job scope (`test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`) — unchanged since PR #493 retired the AWS `test-pixi-cuda` jobs on 10-28. No off-schedule (`workflow_dispatch`) runs this week.

### Days with coverage < full in-scope job count

4 of 7 days — 11-17, 11-18, 11-19, 11-21; the other three (11-20, 11-22, 11-23) were fully clean.

| Date | Primary (03:17–03:24 UTC cron) | Secondary (04:17–04:23 UTC cron) |
|---|---|---|
| 2026-11-17 | 1/3 | SKIP (expected) |
| 2026-11-18 | 2/3 | SKIP (expected) |
| 2026-11-19 | 2/3 | SKIP (expected) |
| 2026-11-20 | 3/3 | SKIP (expected) |
| 2026-11-21 | 2/3 | SKIP (expected) |
| 2026-11-22 | 3/3 | SKIP (expected) |
| 2026-11-23 | 3/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `unclassified` | 5 | 11-17 primary ([44009624638](https://github.com/aqlaboratory/openfold-3/actions/runs/44009624638)): `test-pixi-cuda-brev (openfold3-cuda12)` failed `start-brev-runner`'s "Create Brev runner" step on a TLS certificate mismatch against Brev's own control-plane API (`tls: failed to verify certificate: ... not brevapi.us-west-2-prod.control-plane.brev.dev`); `test-pixi-cuda-brev (openfold3-cuda13)` was cancelled as a matrix fail-fast cascade of that same incident before its own Brev instance finished booting. Neither matches any defined signature (not `aws-capacity`, wrong job/wrong text). 11-18 primary ([44229867604](https://github.com/aqlaboratory/openfold-3/actions/runs/44229867604)) and 11-19 primary ([44450887173](https://github.com/aqlaboratory/openfold-3/actions/runs/44450887173)): `test-pixi-amd (openfold3-rocm7)` failed `actions/checkout@v7`'s workspace-clean sub-step both nights on `##[error]File was unable to be removed Error: EACCES: permission denied, unlink '/home/jan/actions-runner-public/_work/openfold-3/openfold-3/.pytest_cache/.gitignore'` — no defined signature covers a checkout-step EACCES. 11-21 primary ([44860634719](https://github.com/aqlaboratory/openfold-3/actions/runs/44860634719)): `test-pixi-amd (openfold3-rocm7)` failed mid "Build and push test image" step, but both the Actions jobs-logs API and the run-level log archive returned `BlobNotFound`/404 for the AMD jobs — recorded as `unclassified (log unavailable)` per this log's rule, since the actual failure line could not be confirmed. |

**Most frequent class: `unclassified` — the only class observed this week (5 of 5 non-passes), spanning three distinct incidents (a Brev control-plane TLS failure, a two-night AMD runner `.pytest_cache` EACCES permission fault, and an AMD build-push failure with unrecoverable logs).** No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, or `code` occurrences this week.

### Consecutive non-pass streak per job (as of 2026-11-23)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda-brev (openfold3-cuda12)` | **0 — currently passing** | Failed 11-17 (Brev control-plane TLS certificate error), then clean 11-18 through 11-23 — 6 consecutive clean nights. |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | Cancelled 11-17 (fail-fast cascade from cuda12's TLS failure), then clean 11-18 through 11-23 — 6 consecutive clean nights. |
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Failed 11-18 and 11-19 (`.pytest_cache` EACCES), clean 11-20, failed again 11-21 (unreadable build-push failure), then clean 11-22 and 11-23 — 2 consecutive clean nights. |

**Headline: a rockier week than the prior two — four non-clean nights out of seven, but no recurrence of any previously-tracked AWS/GPU/MSA signature.** All five non-passes this week were one-off or short-lived infrastructure faults outside this log's defined classes: a Brev control-plane TLS certificate mismatch (11-17, not recurring since), a two-night AMD runner workspace-permission fault (11-18/11-19, not recurring since — distinct working-directory path from the 10-29–11-02 occurrence of the same symptom), and a single night of an AMD build-push failure whose log could not be retrieved from the GitHub API (11-21). The week closed with three consecutive clean nights (11-21 was the last non-pass); both Brev CUDA legs have now gone 6 nights clean since 11-17, and the AMD leg 2 nights clean since 11-21.

### Brev vs. AWS retirement — already closed out

No new action needed this week. As reported in the 10-28 weekly summary, the formal two-week Brev-vs-AWS comparison found Brev at 95.5% post-fix pass rate, clearing the monitoring brief's 95% bar, and PR #493 "Remove aws GPU workflows" (Jennifer Wei) merged 2026-10-28, retiring the AWS `test-pixi-cuda` jobs outright. The three-job scope has now held for all 7 nights this week.

### Data-source notes

- Built from `daily-status.md` entries for 2026-11-17 through 2026-11-23; today's entries (run #409/#410, 11-23) were fetched live for this scan.
- This session's `gh` CLI had an invalid `GH_TOKEN` (unauthenticated: "The token in GH_TOKEN is invalid."). Live data (workflow runs, job lists, workflow file contents) was instead fetched via the GitHub MCP server's Actions tools (`actions_list`, `actions_get`, `get_job_logs`, `get_file_contents`).
- No repository-variables API call was made this week; `NIGHTLY_CRON`/`RUN_NIGHTLY` continue to be inferred from the workflow's `if:` guard (confirmed against `main`'s `.github/workflows/integration-test.yml` this week) and each run's observed `github.event.schedule`, not read from the live variables API.

---

## Week of 2026-11-10 – 2026-11-16

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current three-job scope (`test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`) — unchanged since PR #493 retired the AWS `test-pixi-cuda` jobs on 10-28. No off-schedule (`workflow_dispatch`) runs this week.

### Days with coverage < full in-scope job count

1 of 7 days — 11-16; the other six (11-10 through 11-15) were fully clean.

| Date | Primary (03:17–03:24 UTC cron) | Secondary (04:17–04:24 UTC cron) |
|---|---|---|
| 2026-11-10 | 3/3 | SKIP (expected) |
| 2026-11-11 | 3/3 | SKIP (expected) |
| 2026-11-12 | 3/3 | SKIP (expected) |
| 2026-11-13 | 3/3 | SKIP (expected) |
| 2026-11-14 | 3/3 | SKIP (expected) |
| 2026-11-15 | 3/3 | SKIP (expected) |
| 2026-11-16 | 0/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `code` | 3 | All three in-scope jobs on 11-16 primary ([43798012521](https://github.com/aqlaboratory/openfold-3/actions/runs/43798012521)): `test-pixi-amd (openfold3-rocm7)`, `test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)` all failed on the identical pytest signature — `test_inference_writes_outputs[msa-*-ubiquitin]` raising `requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.colabfold.com', port=443): Read timed out.` after 5 retries inside `colabfold_msa_server.py`. Filed under `code` per this log's strict signature-matching rule (no literal `TimeoutError: MSA server` string, and none of the three jobs were `cancelled` at a timeout cap, so `msa-hang` does not match), but the simultaneous failure of all three independent runners on an unchanged commit points to an external ColabFold MSA server outage rather than an OpenFold3 defect — see `test-failures.md` 2026-11-16 for the full assessment. |

**Most frequent class: `code` — the only class observed this week (3 of 3 non-passes, all one incident on one night).** No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, or `unclassified` occurrences this week.

### Consecutive non-pass streak per job (as of 2026-11-16)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda-brev (openfold3-cuda12)` | **1 — currently failing** | Clean 11-10 through 11-15 (6 consecutive clean nights), then failed tonight (11-16) on the ColabFold MSA server timeout. |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **1 — currently failing** | Same — clean 11-10 through 11-15, failed tonight on the identical signature. |
| `test-pixi-amd (openfold3-rocm7)` | **1 — currently failing** | Same — clean 11-10 through 11-15, failed tonight on the identical signature. |

**Headline: six clean nights followed by a single synchronized external-service outage.** 11-10 through 11-15 extended the clean streak that began 11-05 to eleven consecutive nights before 11-16 broke it — but the break was not a code regression: all three jobs failed within the same 40-minute window on an unchanged commit (`c3934bb8`, unchanged since 11-15), all on the exact same pytest case family and exception, all against the same external host (`api.colabfold.com`). This is the first `code`-classified incident in this log in recent weeks that is almost certainly infrastructure (MSA server) rather than application code; see the `test-failures.md` entry for 11-16 for the recommendation to add a dedicated classification bucket for this signature if it recurs.

### Brev vs. AWS retirement — already closed out

No new action needed this week. As reported in the 10-28 weekly summary, the formal two-week Brev-vs-AWS comparison (due 10-28, two weeks after Brev jobs were added 10-14 in PR #448) found Brev at 95.5% post-fix pass rate, clearing the monitoring brief's 95% bar, and PR #493 "Remove aws GPU workflows" (Jennifer Wei) merged 2026-10-28 ~10:27 UTC, retiring the AWS `test-pixi-cuda` jobs outright. The three-job scope has now held for all 7 nights this week; both Brev legs' only non-pass this week (11-16) was shared identically with the AMD leg, so it says nothing new about Brev reliability specifically.

### Data-source notes

- Built from `daily-status.md`/`test-failures.md` entries for 2026-11-10 through 2026-11-16; today's entry (run #394/#395, 11-16) was fetched live for this scan.
- This session's `gh` CLI had an invalid `GH_TOKEN` (unauthenticated: "The token in GH_TOKEN is invalid."). Live data (workflow runs, job lists, job logs) was instead fetched via the GitHub MCP server's Actions tools (`actions_list`, `actions_get`, `get_job_logs`).
- `GET /repos/.../actions/variables` was not queried this week; `NIGHTLY_CRON`/`RUN_NIGHTLY` values continue to be inferred from the workflow's `if:` guard (confirmed directly against `main`'s `.github/workflows/integration-test.yml` this week) and each run's observed `github.event.schedule`, not read from the live variables API.

---

## Week of 2026-11-03 – 2026-11-09

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current three-job scope (`test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`) — unchanged since PR #493 retired the AWS `test-pixi-cuda` jobs on 10-28. No off-schedule (`workflow_dispatch`) runs this week.

### Days with coverage < full in-scope job count

2 of 7 days — 11-04 and 11-05; the other five (11-03, 11-06, 11-07, 11-08, 11-09) were fully clean.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-11-03 | 3/3 | SKIP (expected) |
| 2026-11-04 | 2/3 | SKIP (expected) |
| 2026-11-05 | 2/3 | SKIP (expected) |
| 2026-11-06 | 3/3 | SKIP (expected) |
| 2026-11-07 | 3/3 | SKIP (expected) |
| 2026-11-08 | 3/3 | SKIP (expected) |
| 2026-11-09 | 3/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `runner-offline` (candidate, unconfirmed) | 2 | `test-pixi-amd (openfold3-rocm7)` never picked up a runner for two consecutive nights: 11-04 primary ([41766580564](https://github.com/aqlaboratory/openfold-3/actions/runs/41766580564)) sat `QUEUED` the full ~24h with zero steps recorded, auto-cancelled only when 11-05's run opened a new job in the same `cancel-in-progress: true` concurrency group; 11-05 primary ([41961082772](https://github.com/aqlaboratory/openfold-3/actions/runs/41961082772)) sat `QUEUED` past the 2h threshold at scan time, then — per 11-06's follow-up note — eventually got a runner ~10h late and was cancelled 3 minutes into the build-image step, so its final resolution was `cancelled`, not a confirmed runner recovery. `GET /repos/.../actions/runners` remained blocked by this environment's egress proxy both nights, so neither occurrence could be confirmed against live runner status. |

**Most frequent class: `runner-offline` (candidate) — the only class observed this week (2 of 2 non-passes).** No `aws-capacity`, `gpu-unavailable`, `msa-hang`, `parameter-cache`, `build-push`, `code`, or `unclassified` occurrences this week — a marked improvement over the prior two weeks' AMD `EACCES` and ColabFold/AWS-capacity streaks.

### Consecutive non-pass streak per job (as of 2026-11-09)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda-brev (openfold3-cuda12)` | **0 — currently passing** | Clean every night this week (11-03 through 11-09) — 7 consecutive clean nights, extending the streak back through 10-31. |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | Same — clean every night this week, 7 consecutive clean nights. |
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | 4 consecutive clean nights (11-06 through 11-09), since recovering from the 11-04/11-05 dark streak (the job never got picked up by a runner either night). |

**Headline: the cleanest week in this log's recent history.** Only two non-passes all week, both the same AMD self-hosted-runner dark streak (11-04, 11-05) — the job never started, so there was no log to classify beyond the candidate `runner-offline` bucket; it cleared on its own by 11-06 with no human intervention recorded in this log, the same self-resolving pattern seen in the 10-23/10-24 incident. Both Brev CUDA legs passed every single night this week without exception. Zero `aws-capacity`, `code`, or `unclassified` occurrences — a sharp turnaround from the two preceding weeks (10-20–10-26: 6 of 7 nights non-passing; 10-27–11-02: 7 of 7 nights non-passing).

### Brev vs. AWS retirement — already closed out

No new action needed this week. As reported in the 10-28 weekly summary, the formal two-week Brev-vs-AWS comparison (due 10-28, two weeks after Brev jobs were added 10-14 in PR #448) found Brev at 95.5% post-fix pass rate, clearing the monitoring brief's 95% bar, and PR #493 "Remove aws GPU workflows" (Jennifer Wei) merged 2026-10-28 ~10:27 UTC, retiring the AWS `test-pixi-cuda` jobs outright. The three-job scope has now held for all 7 nights this week, and both Brev legs have remained healthy (7/7 clean nights) throughout.

### Data-source notes

- Built from `daily-status.md`/`aws-outage-failures.md` entries for 2026-11-03 through 2026-11-08; today's entry (run #379/#380, 11-09) was fetched live for this scan.
- This session's `gh` CLI had an invalid `GH_TOKEN` (unauthenticated: "The token in GH_TOKEN is invalid."). Live data (workflow runs, job lists, job logs) was instead fetched via the GitHub MCP server's Actions tools (`actions_list`, `actions_get`, `get_job_logs`).
- `GET /repos/.../actions/variables` is still blocked by this environment's egress proxy ("Access to this GitHub Actions path is not permitted through this proxy"), consistent with prior weeks' notes — `NIGHTLY_CRON`/`RUN_NIGHTLY` values were inferred from the workflow's `if:` guard and each run's observed `github.event.schedule`, not read directly.

---

## Week of 2026-10-27 – 2026-11-02

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights. Scope changed mid-week: 10-27 and 10-28 (runs #353, #355) were tracked under the five-job scope (`test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`); PR #493 "Remove aws GPU workflows" merged 2026-10-28 ~10:27 UTC deleted the AWS `test-pixi-cuda` job and its reusable workflow outright, so from 10-29 (run #357) onward the live scope is three jobs (`test-pixi-cuda-brev` cuda12/cuda13 + `test-pixi-amd`). No off-schedule (`workflow_dispatch`) runs this week.

### Days with coverage < full in-scope job count

7 of 7 days — every single night this week had at least one non-pass.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-10-27 | 4/5 | SKIP (expected) |
| 2026-10-28 | 2/5 | SKIP (expected) |
| 2026-10-29 | 2/3 (scope reduced to 3 — AWS retired by PR #493) | SKIP (expected) |
| 2026-10-30 | 1/3 | SKIP (expected) |
| 2026-10-31 | 2/3 | SKIP (expected) |
| 2026-11-01 | 2/3 | SKIP (expected) |
| 2026-11-02 | 2/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `unclassified` | 10 | `test-pixi-amd` concurrency-cancellation, 10-27 primary ([40444773458](https://github.com/aqlaboratory/openfold-3/actions/runs/40444773458)); `test-pixi-cuda` cuda12 + cuda13 `start-aws-runner` and `test-pixi-amd`, all `unclassified (log unavailable)` after a proxy block on the job-logs blob host, 10-28 primary ([40626451630](https://github.com/aqlaboratory/openfold-3/actions/runs/40626451630)); `test-pixi-amd` `EACCES` unlink, 10-29 primary ([40811962445](https://github.com/aqlaboratory/openfold-3/actions/runs/40811962445)); `test-pixi-cuda-brev (openfold3-cuda12)` 60-min timeout-cap cancellation + `test-pixi-amd` `EACCES` unlink, 10-30 primary ([40997176233](https://github.com/aqlaboratory/openfold-3/actions/runs/40997176233)); `test-pixi-amd` `EACCES` unlink, 10-31 primary ([41163871779](https://github.com/aqlaboratory/openfold-3/actions/runs/41163871779)); `test-pixi-amd` `EACCES` unlink, 11-01 primary ([41268908942](https://github.com/aqlaboratory/openfold-3/actions/runs/41268908942)); `test-pixi-amd` `EACCES` unlink, 11-02 primary ([41382737555](https://github.com/aqlaboratory/openfold-3/actions/runs/41382737555)) |

**Most frequent class: `unclassified` — the only class observed this week (10 of 10 non-passes).** No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, or `build-push` occurrences this week.

### Consecutive non-pass streak per job (as of 2026-11-02)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda (openfold3-cuda12)` | **RETIRED** (10-29) | Removed from the workflow by PR #493 (merged 10-28). Last recorded state: FAILED, `unclassified (log unavailable)`, on 10-28; passed clean on 10-27. |
| `test-pixi-cuda (openfold3-cuda13)` | **RETIRED** (10-29) | Same — removed by PR #493. Last recorded state: FAILED, `unclassified (log unavailable)`, on 10-28. |
| `test-pixi-cuda-brev (openfold3-cuda12)` | **0 — currently passing** | 3 consecutive clean nights (10-31 through 11-02), since recovering from 10-30's 60-minute timeout-cap cancellation. |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | 7 consecutive clean nights (10-27 through 11-02) — the week's one unbroken streak. |
| `test-pixi-amd (openfold3-rocm7)` | **7 nights non-passing** | Non-passing every night this week: 10-27 concurrency-cancellation, 10-28 unconfirmable (log-fetch blocked), then 10-29 through 11-02 the identical `EACCES` unlink of `.pytest_cache/.gitignore` — 5 consecutive nights on that exact signature. Still unresolved as of tonight; needs a human to clear the stray file/ownership issue on the `omsf-amd-aupcloud` runner host directly, this log cannot. |

**Headline: the Brev-vs-AWS retirement this log has tracked nightly since 10-14 closed out this week.** The formal two-week mark landed 10-28 (that night's `daily-status.md` entry: 25/30 Brev job-runs passed face-value since 10-14, 25/26 — 96.2% — excluding the pre-fix 10-20/10-21 `g5.4xlarge` catalog-rejection streak, clearing the monitoring brief's 95% bar on the post-fix framing, and recommending the AWS `test-pixi-cuda` jobs be retired). A human acted on it immediately: PR #493 "Remove aws GPU workflows" (author: Jennifer Wei) merged 2026-10-28 ~10:27 UTC, deleting `test-pixi-cuda` and its reusable workflow outright; 10-29's run was the first under the reduced 3-job scope. No further Brev-vs-AWS action needed. Separately, this was otherwise a rough coverage week — every night had at least one non-pass, entirely attributable to the AMD self-hosted runner, dark or failing for all 7 nights running (one-off concurrency-cancellation, then an unconfirmable log-fetch block, then the same `EACCES` workspace-permission fault every night since 10-29, now 5 nights straight and still needing a human fix on the runner host). Both Brev CUDA legs otherwise look healthy: cuda13 passed every night this week without exception, and cuda12's only blemish was a single 60-minute timeout-cap cancellation (10-30) with no recurrence since.

### Data-source notes

- Built from `daily-status.md`/`test-failures.md` entries for 2026-10-27 through 2026-11-01; today's entry (runs #365/#366, 11-02) was fetched live for this scan.
- This session's `gh` CLI had an invalid `GH_TOKEN` (unauthenticated: "The token in GH_TOKEN is invalid."). Live data (workflow runs, job lists, job logs, commit metadata) was instead fetched via the GitHub MCP server's Actions tools (`actions_list`, `actions_get`, `get_job_logs`, `get_commit`).
- `GET /repos/.../actions/variables` is still blocked by this environment's egress proxy ("Access to this GitHub Actions path is not permitted through this proxy"), consistent with prior weeks' notes — `NIGHTLY_CRON`/`RUN_NIGHTLY` values were inferred from the workflow's `if:` guard and each run's observed `github.event.schedule`, not read directly.

---

## Week of 2026-10-20 – 2026-10-26

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, all under the current five-job scope (`test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-cuda-brev (openfold3-cuda12)`, `test-pixi-cuda-brev (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`). No off-schedule (`workflow_dispatch`) runs this week.

### Days with coverage < full in-scope job count

6 of 7 days — only 2026-10-25 passed every tracked job.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-10-20 | 3/5 | SKIP (expected) |
| 2026-10-21 | 0/5 | SKIP (expected) |
| 2026-10-22 | 1/5 | SKIP (expected) |
| 2026-10-23 | 2/5 | SKIP (expected) |
| 2026-10-24 | 2/5 | SKIP (expected) |
| 2026-10-25 | 5/5 | SKIP (expected) |
| 2026-10-26 | 3/5 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `aws-capacity` | 6 | cuda12 & cuda13 direct, 10-23 primary ([39895507300](https://github.com/aqlaboratory/openfold-3/actions/runs/39895507300)); cuda12 direct + cuda13 fail-fast cascade, 10-24 primary ([40058531049](https://github.com/aqlaboratory/openfold-3/actions/runs/40058531049)); cuda12 & cuda13 direct, 10-26 primary ([40264862911](https://github.com/aqlaboratory/openfold-3/actions/runs/40264862911)) |
| `code` | 6 | cuda12, cuda13 & amd, all on the recurring `api.colabfold.com` read-timeout in `test_inference_writes_outputs[msa-no_templates-ubiquitin]`, 10-21 primary ([39539067117](https://github.com/aqlaboratory/openfold-3/actions/runs/39539067117)); cuda13 direct + cuda12 fail-fast cascade + amd (different test, same ColabFold signature), 10-22 primary ([39717308935](https://github.com/aqlaboratory/openfold-3/actions/runs/39717308935)) |
| `unclassified` | 5 | both Brev legs, `g5.4xlarge` "not a recognized type" at `start-brev-runner`, 10-20 primary ([39364702695](https://github.com/aqlaboratory/openfold-3/actions/runs/39364702695)); both Brev legs, identical signature, 10-21 primary ([39539067117](https://github.com/aqlaboratory/openfold-3/actions/runs/39539067117)); `test-pixi-cuda-brev (openfold3-cuda12)` 60-min timeout-cap cancellation (`msa-hang`-like but not matching the defined signature), 10-22 primary ([39717308935](https://github.com/aqlaboratory/openfold-3/actions/runs/39717308935)) |
| `runner-offline` (candidate, unconfirmed) | 2 | `test-pixi-amd (openfold3-rocm7)` QUEUED >2h with no runner pickup, 10-23 primary ([39895507300](https://github.com/aqlaboratory/openfold-3/actions/runs/39895507300)) and 10-24 primary ([40058531049](https://github.com/aqlaboratory/openfold-3/actions/runs/40058531049)) — could not confirm via `/actions/runners` (blocked by proxy) either night; runner resumed picking up jobs on 10-25 with no recorded intervention |

**Most frequent class: tied — `aws-capacity` and `code`, 6 occurrences each.** (`unclassified` close behind at 5, entirely the Brev `g5.4xlarge` catalog issue from 10-20/10-21 plus its 10-22 near-miss timeout; `runner-offline` candidate at 2, both nights now resolved.)

### Consecutive non-pass streak per job (as of 2026-10-26)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-cuda (openfold3-cuda12)` | **1 night non-passing** | FAILED/`aws-capacity` tonight (10-26) only — 10-25 passed clean, so this is a fresh occurrence, not a continuation of the 10-23/10-24 incident. |
| `test-pixi-cuda (openfold3-cuda13)` | **1 night non-passing** | Same pattern — FAILED/`aws-capacity` tonight only; 10-25 passed clean. |
| `test-pixi-cuda-brev (openfold3-cuda12)` | **0 — currently passing** | 4 consecutive clean nights (10-23 through 10-26), since recovering from 10-22's 60-min timeout-cap cancellation. |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | 5 consecutive clean nights (10-22 through 10-26), since recovering from 10-21's `unclassified` Brev-catalog failure. |
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | 2 consecutive clean nights (10-25, 10-26), since recovering from the 10-23/10-24 `runner-offline` dark streak. |

**Headline: this was the roughest 7-night stretch in this log's recent history** — only one fully clean night (10-25) out of seven, with every job hitting at least one non-pass this week except (incidentally) none reaching a 7-for-7 clean run. The week opened with a Brev-only catalog issue (10-20/10-21, fixed by PR #469 on 10-22), transitioned through a ColabFold external-API outage that hit all three non-Brev legs simultaneously (10-21/10-22), and closed with three separate AWS `g5.4xlarge` capacity-exhaustion nights (10-23, 10-24, 10-26) bracketing one fully clean night (10-25). None of this week's non-passes point to an OF3 code regression — every `code`-classified failure traces to the same external ColabFold MSA-server signature seen repeatedly since August, not to a new test failure in library code.

### Brev vs. AWS two-week comparison

Per the monitoring brief, a Brev-vs-AWS pass-rate comparison (with a recommendation to retire the AWS `test-pixi-cuda` jobs if Brev's pass rate exceeds 95%) is due two weeks after the Brev jobs were added. Brev jobs added 2026-10-14 in PR #448 → two-week mark is **2026-10-28**. As of this week's close (2026-10-26), 12 of those 14 days have elapsed — **still not due, 2 days remaining.** Running tally: 21/26 Brev job-runs passed to date (80.8%), still below the 95% bar at face value. However, per this log's running notes since 10-20: 4 of the 5 non-passing Brev job-runs (10-20 ×2, 10-21 ×2) trace to a Brev instance-type catalog rejection (`g5.4xlarge` "not a recognized type"), fixed by PR #469 on 10-22, not to underlying Brev instance unreliability; the fifth (10-22, one leg) was a 60-minute timeout-cap cancellation that never matched a defined failure signature and was flagged `unclassified` rather than attributed to Brev infrastructure. Excluding the four pre-fix catalog-issue job-runs, Brev is 21/22 (95.5%) since PR #469 landed — at or just above the 95% bar. The formal 10-28 report should decide which of these two framings (face-value 80.8%, or post-fix 95.5%) the retirement recommendation should be based on; this week's data alone does not yet resolve that call.

### Data-source notes

- Built from `daily-status.md` entries for 2026-10-20 through 2026-10-25 (runs #338–#350); today's entry (run #351/#352, 10-26) was fetched live for this scan.
- This session's `gh` CLI had an invalid `GH_TOKEN` (unauthenticated: "The token in GH_TOKEN is invalid"); all live data (workflow runs, job lists, job logs) was instead fetched via the GitHub MCP server's Actions tools (`actions_list`, `actions_get`, `get_job_logs`).

---

## Week of 2026-10-13 – 2026-10-19

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights. Scope changed mid-week: 10-13 (run #324) was tracked under the prior three-job scope (`test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`); from 10-14 (run #326) onward the scope expanded to five jobs, adding `test-pixi-cuda-brev (openfold3-cuda12)` and `test-pixi-cuda-brev (openfold3-cuda13)`. No off-schedule (`workflow_dispatch`) runs this week.

### Days with coverage < full in-scope job count

0 of 7 days — every night this week passed every job that was in scope at the time.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-10-13 | 3/3 (pre-expansion scope) | SKIP (expected) |
| 2026-10-14 | 5/5 | SKIP (expected) |
| 2026-10-15 | 5/5 | SKIP (expected) |
| 2026-10-16 | 5/5 | SKIP (expected) |
| 2026-10-17 | 5/5 | SKIP (expected) |
| 2026-10-18 | 5/5 | SKIP (expected) |
| 2026-10-19 | 5/5 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| — | 0 | No non-passes recorded this week. `test-failures.md` and `aws-outage-failures.md` have no entries dated 2026-10-10 through 2026-10-19 — this is the first fully clean 7-night week in this log's history (last non-pass: 10-09, run #316, `aws-capacity` on both CUDA legs). |

**Most frequent class: none — zero non-passes this week.**

No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, `code`, or `unclassified` non-passes, and no QUEUED jobs, this week.

### Consecutive non-pass streak per job (as of 2026-10-19)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Clean every night since at least 10-06 (14 consecutive nights through 10-19 per this log; unaffected by the 10-09 CUDA-leg `aws-capacity` incident, being a self-hosted runner). |
| `test-pixi-cuda (openfold3-cuda12)` | **0 — currently passing** | Last non-pass 10-09 (`aws-capacity`); clean every night since 10-10 (10 consecutive nights through 10-19). |
| `test-pixi-cuda (openfold3-cuda13)` | **0 — currently passing** | Same pattern as cuda12 — last non-pass 10-09, clean every night since 10-10. |
| `test-pixi-cuda-brev (openfold3-cuda12)` | **0 — currently passing** | Clean every night since introduction on 10-14, run #326 (6 consecutive nights through 10-19). |
| `test-pixi-cuda-brev (openfold3-cuda13)` | **0 — currently passing** | Same as the cuda12 Brev leg — clean every night since introduction on 10-14 (6 consecutive nights). |

All five tracked jobs closed the week on a clean streak; the CUDA/AMD legs' streak (10) is longer than the Brev legs' (6) only because Brev was introduced four nights later (10-14), not because of any Brev-side incident.

### Brev vs. AWS two-week comparison

Per the monitoring brief, a brev-vs-AWS pass-rate comparison (with a recommendation to retire the AWS `test-pixi-cuda` jobs if Brev's pass rate exceeds 95%) is due two weeks after the Brev jobs were added. Brev jobs added 2026-10-14 in PR #448 → two-week mark is **2026-10-28**. As of this week's close (2026-10-19), only 6 of those 14 days have elapsed — **not yet due**. Running tally for context: 6/6 nights tracked so far (10-14 through 10-19), both Brev legs (cuda12, cuda13) passing every night, in full agreement with their AWS `test-pixi-cuda` counterparts every time — 100% Brev pass rate to date, 0 divergences. Will compute and report the formal comparison (and the replace-AWS-workflow recommendation if the 95% bar is met) once the 2026-10-28 window closes.

### Data-source notes

- Built from `daily-status.md` entries for 2026-10-13 through 2026-10-18 (runs #324–#335); today's entry (run #336/#337, 10-19) was fetched live for this scan.
- This session's `gh` CLI had an invalid `GH_TOKEN` (unauthenticated: "The token in GH_TOKEN is invalid"); all live data (workflow runs, job lists, job details) was instead fetched via the GitHub MCP server's Actions tools (`actions_list`, `actions_get`).

---

## Week of 2026-10-06 – 2026-10-12

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, against the three tracked jobs: `test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`. One off-schedule (`workflow_dispatch`) run excluded from coverage stats per this log's established convention: run #313 ([37603411922](https://github.com/aqlaboratory/openfold-3/actions/runs/37603411922), 10-07, `jandom/2026-10/ci/fix-daily-tests-after-expandable-segments` @ `6dcb629`) — all three legs passed, pre-validating the fix that landed on `main` later that same day.

### Days with coverage < 3/3

4 of 7 days — 10-06, 10-07, 10-08, and 10-09.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-10-06 | 1/3 | SKIP (expected) |
| 2026-10-07 | 1/3 | SKIP (expected) |
| 2026-10-08 | 1/3 | SKIP (expected) |
| 2026-10-09 | 1/3 | SKIP (expected) |
| 2026-10-10 | 3/3 | SKIP (expected) |
| 2026-10-11 | 3/3 | SKIP (expected) |
| 2026-10-12 | 3/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `aws-capacity` | 4 | cuda12 & cuda13 `start-aws-runner` ("No capacity for g5.4xlarge in any zone of us-east-2 or us-west-2"), 10-08 primary, run #314 ([37723512781](https://github.com/aqlaboratory/openfold-3/actions/runs/37723512781)); cuda12 & cuda13 `start-aws-runner`, same signature, 10-09 primary, run #316 ([37880128785](https://github.com/aqlaboratory/openfold-3/actions/runs/37880128785)) |
| `code` | 2 | cuda12 & cuda13 `FAILED openfold3/tests/test_cuda_allocator.py::test_matches_snapshot - AssertionError: Values are not sufficiently close.` at "Run integration test", 10-07 primary, run #311 ([37567531088](https://github.com/aqlaboratory/openfold-3/actions/runs/37567531088)) |
| `unclassified` | 2 | cuda12 & cuda13, both `CANCELLED` at the job-level `timeout-minutes: 60` cap with no clean `msa-hang` or other signature match, 10-06 primary, run #309 ([37409527801](https://github.com/aqlaboratory/openfold-3/actions/runs/37409527801)) |

**Most frequent class: `aws-capacity` (4 occurrences).**

Four consecutive non-pass nights (10-06 through 10-09) of three different classes, followed by three clean nights (10-10 through 10-12) once `main` settled on `3b9ec5d`/`2496c32`. The 10-08/10-09 `aws-capacity` pair is the same `g5.4xlarge`-exhaustion signature already tracked across the month (runs #252, #282, #284, #291, #295, #299) — now 5 occurrences total since 2026-09-10, all resolved by the next night with no code change required. The 10-07 `code` failure (`test_matches_snapshot`) was fixed same-day by commit `6dcb629` (validated by run #313's `workflow_dispatch`, then clean on the 10-08 nightly's AMD leg and fully clean from 10-10 onward). The 10-06 `unclassified` pair remains open — no human follow-up recorded in `test-failures.md` as of this scan. No `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, or QUEUED non-passes this week.

SKIPPED results from the secondary-slot `if:` guard (every night this week, expected and by design) are tracked in the coverage table above and are not counted in this class table, per the monitor's classification rules.

### Consecutive non-pass streak per job (as of 2026-10-12)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing (7/7 this week)** | Passed every night 10-06 through 10-12, unaffected by any of the week's CUDA-leg non-passes (self-hosted runner, not subject to AWS capacity, and not in the allocator-snapshot or timeout-cap failure paths either). |
| `test-pixi-cuda (openfold3-cuda12)` | **0 — currently passing (3 consecutive clean nights: 10-10, 10-11, 10-12)** | Non-pass every night 10-06–10-09 (`unclassified` timeout → `code` → `aws-capacity` ×2, four different/overlapping causes in a row), then recovered 10-10 and has stayed clean since. |
| `test-pixi-cuda (openfold3-cuda13)` | **0 — currently passing (3 consecutive clean nights: 10-10, 10-11, 10-12)** | Same pattern as cuda12 — non-pass 10-06–10-09, clean 10-10 through tonight. |

Both CUDA legs' non-pass streaks moved in lockstep all week (every incident hit cuda12 and cuda13 simultaneously with an identical signature); the AMD leg never shared a failure with them. The week closes on its best stretch yet: three consecutive 3/3 nights after four consecutive non-pass nights of three unrelated causes.

### Data-source notes

- Built directly from `daily-status.md` entries for 2026-10-06 through 2026-10-12 (runs #309–#323); no independent API re-fetch was needed for days prior to today beyond what's already recorded there.
- Today's entry (run #322/#323, 10-12) was fetched live via the GitHub Actions API (`gh run list`, `gh run view --json jobs`) for job-level state; all three jobs passed, so no log fetch was required.

---

## Week of 2026-09-29 – 2026-10-05

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, against the three tracked jobs: `test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`. No off-schedule (`workflow_dispatch`) runs this week; every run (#295–#308) is a scheduled primary/secondary pair.

### Days with coverage < 3/3

3 of 7 days — 09-29, 10-01, and 10-05.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-09-29 | 1/3 | SKIP (expected) |
| 2026-09-30 | 3/3 | SKIP (expected) |
| 2026-10-01 | 1/3 | SKIP (expected) |
| 2026-10-02 | 3/3 | SKIP (expected) |
| 2026-10-03 | 3/3 | SKIP (expected) |
| 2026-10-04 | 3/3 | SKIP (expected) |
| 2026-10-05 | 0/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `aws-capacity` | 4 | cuda12 & cuda13 `start-aws-runner` ("No capacity for g5.4xlarge in any zone of us-east-2 or us-west-2"), 09-29 primary, run #295 ([36517655108](https://github.com/aqlaboratory/openfold-3/actions/runs/36517655108)); cuda12 & cuda13 `start-aws-runner`, same signature, 10-01 primary, run #299 ([36811446760](https://github.com/aqlaboratory/openfold-3/actions/runs/36811446760)) |
| `unclassified (log unavailable)` | 3 | all three legs (amd, cuda12, cuda13), each failed at "Run integration test", 10-05 primary, run #307 ([37260402169](https://github.com/aqlaboratory/openfold-3/actions/runs/37260402169)) — job logs could not be fetched this scan (organization network-policy denial at the egress proxy for the Azure Blob Storage / `results-receiver.actions.githubusercontent.com` log-redirect hosts, confirmed via the proxy status endpoint, not a GitHub-side error); see `test-failures.md` for detail |

**Most frequent class: `aws-capacity` (4 occurrences).**

Both `aws-capacity` incidents were same-signature `g5.4xlarge` pool exhaustion across all six capacity pools on the CUDA legs' `start-aws-runner` step, with the AMD leg (self-hosted runner) unaffected both times; both recovered cleanly the following night with no fallback-pool retry needed. The 10-05 `unclassified` incident is new this week and distinct in kind — the AMD leg failed too (not just the two CUDA legs, unlike both `aws-capacity` nights), each leg's setup steps all succeeded and the failure was isolated to the "Run integration test" step on all three, but the actual cause could not be confirmed because this session could not read the job logs at all (see `test-failures.md`'s 2026-10-05 entry for the proxy-level evidence). No `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, or `code` non-passes this week.

SKIPPED results from the secondary-slot `if:` guard (every night this week, expected and by design) are tracked in the coverage table above and are not counted in this class table, per the monitor's classification rules.

### Consecutive non-pass streak per job (as of 2026-10-05)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-amd (openfold3-rocm7)` | **1 — currently failing** | PASSED every night 09-29 through 10-04 (6/6), then FAILED tonight (10-05, `unclassified (log unavailable)`) — its first non-pass in at least this week and the prior week. |
| `test-pixi-cuda (openfold3-cuda12)` | **1 — currently failing** | Last non-pass before tonight: FAILED/`aws-capacity`, 2026-10-01 (run #299), recovered the next three nights (10-02 through 10-04, 3/3). Now FAILED again tonight, 10-05, `unclassified (log unavailable)` — different class from the prior non-pass. |
| `test-pixi-cuda (openfold3-cuda13)` | **1 — currently failing** | Same pattern as cuda12: last non-pass 2026-10-01 (`aws-capacity`, run #299), clean 10-02–10-04, now FAILED tonight (10-05, `unclassified (log unavailable)`). |

All three tracked jobs failed simultaneously tonight (10-05) for the first time this week, breaking what had otherwise been a recovering trend after the 09-29/10-01 AWS capacity incidents. Because tonight's failure couldn't be classified from logs, it is not yet known whether this is a shared infrastructure issue (like the AWS incidents) or a real regression in the code under test — flagged for human follow-up in both `daily-status.md` and `test-failures.md`.

### Data-source notes

- Built directly from `daily-status.md` entries for 2026-09-29 through 2026-10-05 (runs #295–#308); no independent API re-fetch was needed for days prior to today beyond what's already recorded there.
- Today's entry (run #307/#308) was fetched live via the GitHub Actions API (`gh run list`, `gh run view --json jobs`) for job-level state, but `GET /repos/aqlaboratory/openfold-3/actions/jobs/<id>/logs` (and the `gh run view --log` / direct-redirect equivalents) all failed with `403 Forbidden` from this session's egress proxy — see `test-failures.md`'s 2026-10-05 entry. This is the first week in this log where a nightly failure could not be classified due to a log-access failure rather than a log signature not matching a known class.

---

## Week of 2026-09-22 – 2026-09-28

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip) across 7 nights, against the three tracked jobs: `test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`. Three off-schedule events excluded from coverage stats per this log's established convention: run #282 ([35818035055](https://github.com/aqlaboratory/openfold-3/actions/runs/35818035055), 09-23 `workflow_dispatch` on `feature/ci-upstream-az-fallback`), run #288 ([36102270668](https://github.com/aqlaboratory/openfold-3/actions/runs/36102270668), 09-25 `workflow_dispatch` on `ci/pr414-integration`, closed 09-26), and run #291 attempt 2 (09-27 manual re-run, closed 09-28).

### Days with coverage < 3/3

2 of 7 days — 09-24 and 09-27.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-09-22 | 3/3 | SKIP (expected) |
| 2026-09-23 | 3/3 | SKIP (expected) |
| 2026-09-24 | 1/3 | SKIP (expected) |
| 2026-09-25 | 3/3 | SKIP (expected) |
| 2026-09-26 | 3/3 | SKIP (expected) |
| 2026-09-27 | 1/3 | SKIP (expected) |
| 2026-09-28 | 3/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `aws-capacity` | 4 | cuda12 & cuda13 `start-aws-runner` ("No capacity for g5.4xlarge in any zone of us-east-2 or us-west-2"), 09-24 primary, run #284 ([35951749406](https://github.com/aqlaboratory/openfold-3/actions/runs/35951749406)); cuda12 & cuda13 `start-aws-runner`, same signature, 09-27 primary, run #291 attempt 1 ([36291703877](https://github.com/aqlaboratory/openfold-3/actions/runs/36291703877)) |

**Most frequent class: `aws-capacity` (4 occurrences) — the only class observed this week.**

Both `aws-capacity` incidents were same-signature `g5.4xlarge` pool exhaustion across all six capacity pools on the CUDA legs' `start-aws-runner` step, with the AMD leg (self-hosted runner) unaffected both times. The 09-27 incident (run #291) was resolved same day: a manual re-run (attempt 2, 14:38–15:20 UTC) passed 3/3 with both CUDA legs launching on pool 1 with no fallback needed — see `daily-status.md`'s 09-28 "Closing run #291" note. No `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, `code`, or `unclassified` non-passes this week. (Run #288's `code` failures — a stored-snapshot/runtime mismatch in `test_cuda_allocator.py::test_matches_snapshot` — are excluded from this count since that run is a `workflow_dispatch` validation run, not nightly coverage.)

SKIPPED results from the secondary-slot `if:` guard (every night this week, expected and by design) are tracked in the coverage table above and are not counted in this class table, per the monitor's classification rules.

### Consecutive non-pass streak per job (as of 2026-09-28)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | No non-pass at all this week (7/7 nights PASSED); unaffected by both AWS-capacity outages (09-24, 09-27) since it runs on the self-hosted AMD runner, not AWS EC2. |
| `test-pixi-cuda (openfold3-cuda12)` | **0 — currently passing** | Last non-pass: FAILED/`aws-capacity`, 2026-09-27 (run #291 attempt 1). Recovered same night via manual re-run (attempt 2) and again on the regular 09-28 nightly (run #293). |
| `test-pixi-cuda (openfold3-cuda13)` | **0 — currently passing** | Last non-pass: FAILED/`aws-capacity`, 2026-09-27 (run #291 attempt 1). Same recovery pattern as cuda12. |

All three tracked jobs are currently on a green streak entering the next week, with tonight (09-28) a clean 3/3 primary nightly.

### Data-source notes

- Built directly from `daily-status.md` entries for 2026-09-22 through 2026-09-28 (runs #279–#294, plus the run #291 attempt-2 re-run and the run #288 closing note); no independent API re-fetch was needed beyond confirming today's two new runs (#293, #294) and the run #291 re-run, which were fetched live via the GitHub Actions API for this scan.
- `GET /repos/aqlaboratory/openfold-3/actions/variables` and `/repos/aqlaboratory/openfold-3/actions/runners` remain unattempted this week (not required — no anomalous `if:`-guard skip occurred on the primary slot).

---

## Week of 2026-09-15 – 2026-09-21

**Scope:** 7 primary nightly runs (`17 3 * * *`) + 7 secondary nightly runs (`17 4 * * *`, all expected-skip post-PR #405) across 7 nights, against the three tracked jobs: `test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`. One `workflow_dispatch` validation run (run #272, 09-18, `feature/rcsb-template-call-fix`) excluded from coverage stats per this log's established convention.

### Days with coverage < 3/3

3 of 7 days — 09-16, 09-17, and 09-19.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-09-15 | 3/3 | SKIP (expected, post-PR #405 guard) |
| 2026-09-16 | 1/3 | SKIP (expected) |
| 2026-09-17 | 0/3 | SKIP (expected) |
| 2026-09-18 | 3/3 | SKIP (expected) |
| 2026-09-19 | 0/3 | SKIP (expected) |
| 2026-09-20 | 3/3 | SKIP (expected) |
| 2026-09-21 | 3/3 | SKIP (expected) |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `code` | 8 | 09-16 primary: cuda12 FAILED (`RuntimeError: Failed to fetch chain ID mappings from RCSB for 218 entries` — `data.rcsb.org` read-timeout) + cuda13 fail-fast CANCELLED, run #266 ([35052050368](https://github.com/aqlaboratory/openfold-3/actions/runs/35052050368)); 09-17 primary: amd FAILED + cuda13 FAILED (same RCSB chain-ID-mapping timeout signature) + cuda12 fail-fast CANCELLED, run #268 ([35178424759](https://github.com/aqlaboratory/openfold-3/actions/runs/35178424759)); 09-19 primary: amd FAILED + cuda13 FAILED (`requests.exceptions.ConnectionError` — `api.colabfold.com` read-timeout) + cuda12 fail-fast CANCELLED, run #273 ([35418661454](https://github.com/aqlaboratory/openfold-3/actions/runs/35418661454)) |

No `aws-capacity`, `gpu-unavailable`, `runner-offline`, `msa-hang`, `parameter-cache`, `build-push`, or `unclassified` non-passes this week — every non-pass job this week traces to a pytest FAILED line with an exception from test/library code (an external RCSB or ColabFold API read-timeout surfaced through `openfold3/core/data/tools/rscb.py` or `colabfold_msa_server.py`), or a matrix `fail-fast` CANCELLED cascade attributed to that same failing sibling.

**Most frequent class: `code` (8 occurrences) — the only class observed this week.**

SKIPPED results from the secondary-slot `if:` guard (every night this week, expected and by design since PR #405) are tracked in the coverage table above and are not counted in this class table, per the monitor's classification rules (SKIPPED is explained via the `if:` guard, not a log signature).

### Consecutive non-pass streak per job (as of 2026-09-21)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Last non-pass: FAILED/`code` (ColabFold `api.colabfold.com` timeout), 2026-09-19 (run #273). 2 consecutive PASSED since (09-20, 09-21). Also non-pass 09-17 (RCSB timeout) with a clean 09-18 in between. |
| `test-pixi-cuda (openfold3-cuda12)` | **0 — currently passing** | Last non-pass: fail-fast CANCELLED (tied to `code`), 2026-09-19. 2 consecutive PASSED since (09-20, 09-21). |
| `test-pixi-cuda (openfold3-cuda13)` | **0 — currently passing** | Last non-pass: FAILED/`code`, 2026-09-19. 2 consecutive PASSED since (09-20, 09-21). |

All three tracked jobs are currently on a green streak, with tonight (09-21) the second consecutive 3/3 night. No job has an active non-pass streak entering the next week.

### Data-source notes

- Built directly from `daily-status.md` entries for 2026-09-15 through 2026-09-21 (runs #264–#278); no independent API re-fetch was needed since the coverage table and per-job notes for this window were already recorded contemporaneously by this monitor.
- `GET /repos/aqlaboratory/openfold-3/actions/variables` and `/repos/aqlaboratory/openfold-3/actions/runners` remain blocked in this execution environment (`403 Access to this GitHub Actions path is not permitted through this proxy`), so the live `RUN_NIGHTLY`/`NIGHTLY_CRON` variable values still could not be confirmed directly this week either — not required this week since no anomalous skip occurred on the primary slot.

---

## Week of 2026-09-08 – 2026-09-14

**Scope:** 13 scheduled nightly runs (primary `17 3 * * *` + secondary `17 4 * * *`, across 7 nights; one `workflow_dispatch` validation run on 2026-09-11 excluded from coverage stats) against the three tracked jobs: `test-pixi-cuda (openfold3-cuda12)`, `test-pixi-cuda (openfold3-cuda13)`, `test-pixi-amd (openfold3-rocm7)`.

### Days with coverage < 3/3

All 7 days — **no day this week reached full 3/3 coverage** on either nightly slot.

| Date | Primary (03:17 UTC cron) | Secondary (04:17 UTC cron) |
|---|---|---|
| 2026-09-08 | 0/3 | 0/3 |
| 2026-09-09 | 0/3 | 0/3 |
| 2026-09-10 | 0/3 | 0/3 |
| 2026-09-11 | 1/3 | 1/3 |
| 2026-09-12 | 1/3 | 1/3 |
| 2026-09-13 | 1/3 | 1/3 |
| 2026-09-14 | 1/3 | 1/3 |

### Count per failure/non-pass class

| Class | Count | Where |
|---|---|---|
| `aws-capacity` | 4 | cuda12 & cuda13 `start-aws-runner`, 09-09 primary ([34307353805](https://github.com/aqlaboratory/openfold-3/actions/runs/34307353805)); cuda12 `start-aws-runner` + cuda13 cascade-cancel, 09-10 primary ([34433550459](https://github.com/aqlaboratory/openfold-3/actions/runs/34433550459)) |
| `unclassified (log unavailable)` | 3 | amd `Build and push test image`, 09-09 primary+secondary, 09-10 primary — job logs returned HTTP 404 each time |
| `code` | 2 | amd `requests.exceptions.ConnectionError` (ColabFold API timeout) inside `test_inference_writes_outputs[msa-no_templates-ubiquitin]`, 09-08 primary+secondary — matches the `code` signature (pytest FAILED line + exception from test/library code) even though the underlying trigger is an external-service flake |
| `parameter-cache` | 2 | cuda13 FAILED + cuda12 fail-fast CANCELLED, 09-11 primary ([34558633289](https://github.com/aqlaboratory/openfold-3/actions/runs/34558633289)) |
| `runner-offline` (candidate, unconfirmed) | 1 | amd QUEUED ~9h13m before a runner picked it up, 09-10 secondary ([34437358055](https://github.com/aqlaboratory/openfold-3/actions/runs/34437358055)), missing label `amd-gpu` — could not confirm via `/actions/runners` (blocked by proxy) whether the self-hosted runner was actually offline at that time |

**Most frequent class: `aws-capacity` (4 occurrences).**

SKIPPED results from the `test-pixi-cuda` `if:` guard (09-08, 09-09 secondary, 09-10 secondary as expected non-`NIGHTLY_CRON` slots; 09-12/09-13/09-14 primary as the still-unresolved anomaly — see `daily-status.md`) are tracked in the coverage table above and are not double-counted in this class table, per the monitor's classification rules (SKIPPED is explained via the `if:` guard, not a log signature).

### Consecutive non-pass streak per job (as of 2026-09-14)

| Job | Current streak | Detail |
|---|---|---|
| `test-pixi-amd (openfold3-rocm7)` | **0 — currently passing** | Last non-pass: QUEUED/runner-offline candidate, 2026-09-10 secondary. 8 consecutive PASSED runs since (both slots, 09-11 through 09-14). |
| `test-pixi-cuda (openfold3-cuda12)` | **7/7 nights without a single PASSED result** | SKIPPED (09-08) → FAILED/`aws-capacity` (09-09) → FAILED/`aws-capacity` (09-10) → CANCELLED/fail-fast tied to `parameter-cache` (09-11) → SKIPPED (09-12, 09-13, 09-14 — `if:` guard anomaly, 3rd consecutive night as of tonight). |
| `test-pixi-cuda (openfold3-cuda13)` | **7/7 nights without a single PASSED result** | SKIPPED (09-08) → FAILED/`aws-capacity` (09-09) → CANCELLED/`aws-capacity` cascade (09-10) → FAILED/`parameter-cache` (09-11) → SKIPPED (09-12, 09-13, 09-14). |

**Headline: neither CUDA matrix leg has produced a single PASSED nightly result in the last 7 days.** Three nights of AWS-capacity/parameter-cache failures (09-08 through 09-11) were followed immediately by three nights of the `RUN_NIGHTLY`/`NIGHTLY_CRON` guard skipping CUDA outright (09-12 through 09-14, still unresolved as of tonight). PR #404's parameter-cache fix (merged 2026-09-11) has never once been exercised by nightly CI.

### Data-source notes

- The structured 3-job coverage table in `daily-status.md` was only established starting 2026-09-11; job-level states for 09-08 through 09-10 were reconstructed for this summary directly from the GitHub Actions API (`list_workflow_jobs` per run) and cross-checked against the existing `aws-outage-failures.md` / `test-failures.md` entries for those dates.
- `GET /repos/aqlaboratory/openfold-3/actions/variables` and `/repos/aqlaboratory/openfold-3/actions/runners` are both blocked in this execution environment (`403 Access to this GitHub Actions path is not permitted through this proxy`), so the live `RUN_NIGHTLY`/`NIGHTLY_CRON` variable values and the historical `amd-gpu` runner-offline status could not be confirmed directly. Both remain flagged for a human to check under Settings → Actions.

---
