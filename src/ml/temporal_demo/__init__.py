"""Protocol for TerraSpectra's offline synthetic temporal demonstration."""

EXPERIMENT_ID = "synthetic_temporal"
GENERATOR_VERSION = "aligned_elliptical_progression_v1"
SCENE_SHAPE = (32, 32, 204)
OBSERVATION_INTERVAL_DAYS = 7
HISTORICAL_DAYS = (0, 7, 14, 21, 28)
HELD_OUT_DAYS = (35, 42, 49)
FORECAST_ORIGIN_DAY = HISTORICAL_DAYS[-1]
HORIZONS = tuple(day - FORECAST_ORIGIN_DAY for day in HELD_OUT_DAYS)
HISTORY_EVIDENCE = "procedural_synthetic_history"
PROJECTION_EVIDENCE = "model_synthetic_projection"
EVALUATION_EVIDENCE = "held_out_synthetic_evaluation"
GAIN_BANDS = (82, 101)
LOSS_BANDS = (153, 172)

PROVENANCE = {
    "data_provenance": "synthetic_only",
    "scientific_validation": False,
    "independent_real_validation": False,
    "public_inference_eligible": False,
}
LIMITATIONS = (
    "Observations and stress masks originate from a procedural simulator in scene coordinates.",
    "The model projects a synthetic stress fraction and does not predict confirmed fungal infection.",
    "No real disease onset or three-week lead time has been validated.",
    "Three held-out observations of one simulated scene do not provide independent real-world biological validation.",
    "The scalar projection provides no future pixel-level risk map or uncertainty interval.",
    "Do not use the model for agricultural treatment decisions.",
)

EVIDENCE = {"experiment_id": EXPERIMENT_ID, **PROVENANCE, "limitations": list(LIMITATIONS)}


def sequence_id(seed: int) -> str:
    return f"synthetic-temporal-v1-seed-{seed}"
