# Machine Overheating Early-Warning Predictor — MLOps OPPE-1 (Sept 2026)

**Student:** 23F2004126

At every minute `t`, predict whether a machine will be overheating (bearing
temperature >= 90.0 °C) **10 minutes later**, from minute-level sensor
readings. The point of the repository is the MLOps pipeline — DVC for data
versioning, Feast for the feature store, MLflow for tracking and the model
registry, and GitHub Actions + CML for CI — not the model's accuracy.

## Results

| | Iteration 1 (v0 only) | Iteration 2 (v0 + v1) |
|---|---|---|
| Usable rows | 40,866 | 90,149 |
| Train / test rows | 32,633 / 8,233 | 70,474 / 19,675 |
| Best class-1 F1 | 0.6566 | **0.6851** |

The champion is `iter2-logreg_C0.01_wbalanced`, registered as
`overheat-predictor` v1 with alias `champion`. On the DVC-tracked iteration-2
test set it scores **precision 0.5359, recall 0.9493, F1 0.6851** over 19,675
rows containing 1,242 positives (6.31%). A `DummyClassifier` baseline in the
same sweep reaches F1 0.058, which is why accuracy alone is not reported:
predicting "never overheating" would score 93.7% accuracy while never warning
the maintenance team once. Adding the v1 data measurably improved class-1 F1.

## Feature definitions

All windows are per machine, time-based and backward-looking only. The data is
unsorted and minutes are missing, so everything is computed on a per-machine
`DatetimeIndex`, never on row offsets.

| Feature | Definition |
|---|---|
| `temp_mean_15` | mean `temperature_c` over readings in `(t-15min, t]` |
| `vib_std_5` | sample std of `vibration_mm_s` over `(t-5min, t]`; null if < 2 readings |
| `rpm_change_10` | `rpm` at `t` minus `rpm` at **exactly** `t-10min`; null if absent |
| `overheat_10` (target) | 1 if `temperature_c` at **exactly** `t+10min` >= 90.0, else 0; row dropped if absent |

Values were verified against the published output of `reference_features.ipynb`
in the data repository before any pipeline code was written.

### Release-note handling

- **v1 is in Fahrenheit** (`temperature_f`) — converted with `(F-32)*5/9`.
- **At-least-once export** — 360 exact duplicate rows inside v1.
- **30-minute v0/v1 overlap** — 445 rows. 805 duplicates removed in total.
  `v0` wins the overlap (native Celsius, no conversion rounding); the two agree
  to within 0.0022 °C and vibration/rpm are identical, so the choice is
  immaterial but deterministic.
- **New machines** M16–M18 appear only in v1 (18 machines in iteration 2).

## Repository contents

### Pipeline code

| Path | Utility |
|---|---|
| `src/features.py` | The feature and target definitions, F→C conversion, deduplication to one reading per `(machine_id, timestamp)`, and the chronological split. Imported by every other stage and by the tests. |
| `src/prepare.py` | Stage 1. Loads the raw version(s) for one iteration, deduplicates, computes features and target, drops incomplete rows, and writes the Feast source parquet, the entity+label parquet, and (iteration 2) `data/test.csv`. |
| `src/feast_build.py` | Stage 2. Retrieves features through the `overheat_model_v1` feature service with `get_historical_features`, batched to cap peak RAM, and writes the train/test parquets. |
| `src/train.py` | Stage 3. Runs the 18-run tuning sweep across both iterations, logs every run to the `oppe1-overheat` experiment, and promotes the best class-1 F1 to `overheat-predictor@champion`. |
| `src/evaluate.py` | Stage 4, also what CI runs. Loads `models:/overheat-predictor@champion`, scores `data/test.csv`, and writes metrics, the confusion-matrix plot and the CML report body. |
| `conftest.py` | Puts `src/` on `sys.path` so pytest can import the pipeline modules. |

### Feature store

| Path | Utility |
|---|---|
| `feature_repo/definitions.py` | The `machine` entity (keyed on `machine_id`), the `machine_sensor_features` feature view holding the three features, and the `overheat_model_v1` feature service over it. |
| `feature_repo/feature_store.yaml` | Feast config: local provider, sqlite online store, **DuckDB** offline store (see Errors below). |

### Tests

| Path | Utility |
|---|---|
| `tests/test_features.py` | One sanity test per feature plus the target. Each builds raw rows, runs them through the pipeline's own code, and checks the result against an independent plain-Python re-implementation *and* against the reference notebook's published values. Also covers F→C conversion, deduplication, and the split. |

### Scripts

| Path | Utility |
|---|---|
| `scripts/00_grant_course_team.sh` | Grants the course team `viewer`, `container.viewer` and `storage.objectViewer` on the GCP project. |
| `scripts/01_gcp_infra.sh` | The cloud setup as code: APIs, GCS bucket, public read for CI, the compute instance, and the MLflow firewall rule. |
| `scripts/02_dvc_init_push.sh` | `dvc init`, both GCS remotes, `dvc add` of each data version, `dvc push`. |
| `scripts/03_dvc_restore_demo.sh` | Deletes both raw payloads and the DVC cache, restores them with `dvc pull`, and verifies the checksums are unchanged. |
| `scripts/04_feast_apply_materialize.sh` | `feast apply`, lists the registered objects, materializes to the online store. |
| `scripts/05_mlflow_server.sh` | Starts the MLflow tracking + registry server with `--serve-artifacts`, outside the repo so no binaries are committed. |
| `scripts/06_run_pipeline.sh` | The end-to-end run: both iterations through Feast into MLflow, then DVC-tracks the test set and checks the CI evaluation path locally. |
| `scripts/07_freeze_ci_reqs.sh` | Pins CI's scikit-learn to the version that trained the model. |

### Configuration and outputs

| Path | Utility |
|---|---|
| `.github/workflows/ci.yml` | CI on every pull request to `main`: `dvc pull` the test set, load the champion from MLflow, compute class-1 metrics, run pytest, post a CML comment. |
| `params.yaml` | Thresholds, window sizes, split fraction, Feast and MLflow names, and the tuning grid in one place. |
| `requirements.txt` | The VM environment (training + Feast + DVC). |
| `requirements-ci.txt` | The minimal CI environment, with scikit-learn pinned to match the training environment. |
| `.dvc/config` | The two DVC remotes: `gcsremote` (gs://, read-write) and `gcshttp` (public HTTPS, used by CI). |
| `data/raw/machines_v0.csv.dvc`, `machines_v1.csv.dvc` | The committed pointers for the two data snapshots. The CSVs themselves live in GCS. |
| `data/test.csv.dvc` | The pointer for the iteration-2 test set that CI evaluates against. |
| `reports/*.json`, `reports/leaderboard.md` | Row counts, duplicate counts, class balance, split cut-off, per-iteration metrics, the full 18-run leaderboard, and the champion record. |
| `AI_TOOL_USAGE.md` | How AI tooling was used, with the conversation link. |

Model binaries, the MLflow store and the dataset splits are deliberately **not**
committed — they live in GCS and on the instance, reachable through the DVC
pointers and the MLflow registry.

## How to run it

```bash
bash scripts/00_grant_course_team.sh <PROJECT_ID>
BUCKET=<bucket> bash scripts/01_gcp_infra.sh <PROJECT_ID>   # on a workstation
BUCKET=<bucket> bash scripts/02_dvc_init_push.sh            # on the instance
bash scripts/05_mlflow_server.sh
bash scripts/06_run_pipeline.sh
bash scripts/03_dvc_restore_demo.sh
pytest -q
```

## Cloud setup

A single `e2-standard-4` Compute Engine instance (4 vCPU, 16 GB RAM, Debian 12,
30 GB balanced disk) in `asia-south1-a`, created with
`--scopes=cloud-platform` so DVC reaches the bucket through the instance
service account with no key file on disk, and tagged `mlflow` so one firewall
rule exposes port 5000 to GitHub Actions. GCS bucket `mlops-oppe1-23f2004126`
in `asia-south1` is the DVC remote.

16 GB is not arbitrary — see the first error below.

## Errors encountered and how they were resolved

**1. Feast's point-in-time join ran out of memory.** With Feast's default
`file` offline store, `get_historical_features` took 34 s and 2.3 GB of RAM for
just 1,000 entity rows, and the process was OOM-killed on the full ~90k. The
cost is in the entity × feature comparison, so batching alone did not save it.
Switching the offline store to **DuckDB**, which performs the as-of join in
SQL, and retrieving in batches of 10,000 entity rows brought the full retrieval
to 55 s at about 5.3 GB peak, with byte-identical output. This is why the
instance is sized at 16 GB rather than 8 GB.

**2. MLflow refused to serialise tree models.** MLflow 3.x serialises sklearn
models with skops, which rejects `sklearn.tree._tree.Tree` as an untrusted type
unless `skops_trusted_types` is passed. Rather than widen the trusted list, the
sweep uses a `StandardScaler` + `LogisticRegression` pipeline, which has no
untrusted types and stays portable across MLflow versions. Model quality is not
graded, so this cost nothing.

**3. GitHub rejected the push of the CI workflow.** A classic personal access
token with only `repo` scope cannot create or update files under
`.github/workflows/`; the `workflow` scope is required in addition.

**4. Bucket IAM could not be changed from the instance.** On the VM, gcloud
authenticates as the compute service account, which lacks
`storage.buckets.getIamPolicy`. The binding was applied from Cloud Shell as the
project owner instead.

**5. MLflow refused CI requests with HTTP 403 "Invalid Host header - possible DNS rebinding attack detected".** MLflow 3.x validates the Host header against `--allowed-hosts`, which defaults to localhost and private IPs only. GitHub Actions reaches the server on the public IP, so that address must be named explicitly at startup.
