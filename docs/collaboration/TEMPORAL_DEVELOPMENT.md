# PourWorld temporal estimation collaboration

The collaborator owns causal temporal state estimation. Control development stays
on `feature/predictive-control`; temporal development uses
`feature/temporal-estimation`. `main` is the stable integration target. The existing
`master` and its history are preserved. This initial bootstrap is proposed through
a pull request; it does not directly modify stable-line code.

## Clone and run without a robot or private data

```bash
git clone --branch feature/temporal-estimation https://github.com/Louis-24000614/Tea.git
cd Tea
python -m venv .venv
# Activate the environment using your platform's normal command.
python -m pip install -r requirements-collaboration.txt
python -m unittest discover -s tests -p test_system_s1.py -v
python -m unittest discover -s tests -p test_temporal_collaboration.py -v
python tools/evaluate_temporal.py --demo --output artifacts/collaboration/demo.json
```

The repository is private: obtain an invitation first. Existing Git history includes
legacy ROS/trajectory assets; for a small working tree you can instead use
`git clone --filter=blob:none --sparse --branch feature/temporal-estimation URL`,
then `git sparse-checkout set liquid tools tests docs/collaboration .github`.
No GPU, ROS installation, model weights or hardware connection is needed for these
commands. Do not launch legacy robot entrypoints to test the estimator.

## One authoritative interface

Read [TEMPORAL_API.md](TEMPORAL_API.md), copied from the completed S1 specification.
The actual types live only in `liquid/system/interfaces.py`: do not copy or rename
them into a second implementation. The included S1 modules are unchanged source
copies from the research workspace, not a redesign. The reference document's
research-only runner paths describe that original workspace; this collaboration
checkout provides the portable evaluator above instead.

Implement `LiquidStateEstimator.reset()` and
`update(VisualObservation) -> LiquidState`. Support a fresh sequence, missing/NaN
observations, unknown/repeated/backward timestamps, variable time gaps, causal
level-rate estimation and explicit uncertainty. Report prediction-only updates
with `observation_valid=False` and maintain `time_since_valid`. State uncertainty
is a normalized proxy standard deviation; state rate is proxy units/second.
Source confidence is not a calibrated probability. Explain any different reset,
outlier rejection or uncertainty calibration policy in the PR.

Normalized visual level, ABCD pixel geometry and physical mL are distinct.
Without calibration, leave estimated volume unknown. Geometry-only observations
must not acquire an invented level/volume mapping. No particular neural model,
Transformer, RNN or Belief architecture is required.

Expose a zero-argument factory returning your estimator, then compare against
the same single-frame/EMA/Kalman inputs:

```bash
python tools/evaluate_temporal.py --demo --estimator your_module:make_estimator --output artifacts/collaboration/partner.json
python tools/evaluate_temporal.py --input /path/to/local.csv --level-column pred_fill_ratio_single --gt-column gt_fill_ratio --output artifacts/collaboration/offline.json
```

CSV requires `frame_id`, integer `timestamp_ns`, and the chosen level column.
Optional columns: `confidence`, `visibility`, and the chosen normalized GT column.
Blank/nonfinite observations remain missing. Missing GT yields null error metrics,
not fabricated labels. Record one sequence per CSV and reset between sequences.
Subtract the integer ns origin before conversion to seconds. Real recorded
nominal-FPS times are not proven camera/robot synchronization. Passive replay
cannot demonstrate closed-loop control success; demo output is synthetic only.

## Pull requests

1. `git fetch origin`, then work on `feature/temporal-estimation` (or a personal
   branch created from it). Coordinate before pushing a shared branch.
2. Add your estimator and focused tests; retain existing contracts and baselines.
3. Run both test commands above and an offline comparison. Keep actual datasets,
   weights and generated outputs outside Git.
4. Stage explicit files, review `git diff --cached`, commit and push normally.
5. Open a PR into `main` (or into the shared feature branch for an intermediate
   integration). State data/timestamp provenance, causal behavior, reset policy,
   missing-frame handling, uncertainty meaning and reproducible validation.
6. Merge through review and required checks. Do not force-push, rewrite history,
   delete other branches or bypass protection rules. If bootstrap has not merged,
   base your work on its feature branch to retain the interface files.

## Assets and permissions

Research artifacts stay in the existing research workspace:
`analysis/pourworld/system_s1/{TEMPORAL_API.md,REPORT.md,S1_results.zip}` and
`analysis/pourworld/system_s2/`. They are not uploaded as part of this bootstrap.
Do not commit credentials, `.env`, private keys, personal paths, raw recordings,
annotations, third-party datasets, weights, checkpoints or environments. Ignore
rules do not untrack files already committed; inspect the staged diff every time.
Legacy tracked assets already in the upstream history are retained unchanged.

A repository administrator must invite the collaborator under Settings >
Collaborators and teams, set `main` as default if desired, and configure main's PR
review/CI protection rules. The current setup identity has push permission but no
administrator permission. No invitation is sent automatically.
