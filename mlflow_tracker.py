"""Reusable MLflow experiment tracking utilities."""

import mlflow

from src.config import MLFLOW_TRACKING_URI


def log_experiment(
    experiment_name,
    run_name,
    params,
    metrics,
    artifacts=None,
    tags=None
):
    """Log experiment parameters, metrics and artifacts."""

    # Configure tracking database
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Select experiment
    mlflow.set_experiment(experiment_name)

    # Start experiment run
    with mlflow.start_run(run_name=run_name) as run:

        # Log parameters
        mlflow.log_params(params)

        # Log performance metrics
        mlflow.log_metrics(metrics)

        # Log optional artifacts
        if artifacts:

            for artifact in artifacts:

                mlflow.log_artifact(str(artifact))

        # Log optional tags
        if tags:

            mlflow.set_tags(tags)

        run_id = run.info.run_id

    print("Experiment logged successfully")
    print("Experiment:", experiment_name)
    print("Run Name:", run_name)
    print("Run ID:", run_id)

    return run_id