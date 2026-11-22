"""Feast declarations for the OPPE-1 overheat predictor.

Names required verbatim by the problem statement:
  feature view     machine_sensor_features
  feature service  overheat_model_v1
"""
from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.types import Float64
from feast.value_type import ValueType

HERE = Path(__file__).resolve().parent

# Entity keyed on machine_id, as required by the statement.
machine = Entity(
    name="machine",
    join_keys=["machine_id"],
    value_type=ValueType.STRING,
    description="Spindle machine on the factory floor (M01-M18)",
)

# Offline source: the feature table written by src/prepare.py for the current
# data iteration.  Re-running prepare + `feast apply` + materialize is how a
# new data version reaches the store.
machine_sensor_source = FileSource(
    name="machine_sensor_readings",
    path=str(HERE / "data" / "machine_sensor_features.parquet"),
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
    description="Backward-looking window features per (machine_id, minute)",
)

machine_sensor_features = FeatureView(
    name="machine_sensor_features",
    entities=[machine],
    ttl=timedelta(days=365),
    schema=[
        Field(name="temp_mean_15", dtype=Float64),
        Field(name="vib_std_5", dtype=Float64),
        Field(name="rpm_change_10", dtype=Float64),
    ],
    source=machine_sensor_source,
    online=True,
    description="Mean temp over 15 min, vibration std over 5 min, 10-min rpm delta",
)

overheat_model_v1 = FeatureService(
    name="overheat_model_v1",
    features=[machine_sensor_features],
    description="Feature set consumed by the overheat-predictor model",
)
