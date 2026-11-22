# AI Tool Usage Document

**Student:** 23F2004126
**Exam:** MLOps OPPE-1, Sept 2026
**AI tool used:** Claude (Anthropic)

The course team confirmed in the pre-OPPE session that open internet and LLM
use are permitted with no restrictions.

## Conversation link

https://claude.ai/share/cfbcdebb-0ec2-4d1e-a7ae-cc2a0f0eb8c4

## What the AI tool was used for

**Problem analysis.** Reading the problem statement and the data repository's
release notes, and confirming what the v0/v1 format difference actually implies
(v1 reports `temperature_f` in Fahrenheit; a 30-minute overlap with v0; an
at-least-once export producing duplicate rows).

**Verifying the feature definitions.** The three feature definitions were
cross-checked against the published output of `reference_features.ipynb` before
any pipeline code was written, so that the `(t-15min, t]` window semantics, the
`min_periods=2` null rule for `vib_std_5`, and the exact-match lag for
`rpm_change_10` were confirmed rather than assumed.

**Code generation.** The pipeline modules (`src/`), the Feast declarations
(`feature_repo/`), the pytest sanity tests (`tests/`), the shell scripts
(`scripts/`) and the GitHub Actions workflow were drafted with AI assistance.

**Debugging.** Three failures were diagnosed and fixed with AI assistance:

1. *Feast point-in-time join ran out of memory.* With Feast's default `file`
   offline store, `get_historical_features` took 34 s and 2.3 GB for only 1,000
   entity rows and was OOM-killed on the full ~90k. Fixed by switching the
   offline store to **DuckDB** and retrieving in batches of 10,000 entity rows.
   This is also why the instance was sized at 16 GB RAM.

2. *MLflow refused to serialise tree models.* MLflow 3.x serialises sklearn
   models with skops, which rejects `sklearn.tree._tree.Tree` as an untrusted
   type unless `skops_trusted_types` is passed. The sweep was changed to a
   scaled `LogisticRegression`, which avoids the problem entirely. Model
   quality is not graded, so this cost nothing.

3. *GitHub rejected the push of the CI workflow.* A classic personal access
   token with only `repo` scope cannot create or update files under
   `.github/workflows/`; the `workflow` scope is additionally required.

## Verification performed

Every number the pipeline reports was reproduced independently before being
accepted: the feature values against the reference notebook, and the row
counts, duplicate counts and class balance against a separate profiling run of
the raw CSVs.

## What was not AI-generated

All GCP infrastructure actions (project configuration, IAM grants, bucket
creation, instance sizing, firewall rules), all command execution, the MLflow
server operation, and the screencast were carried out by the student.
