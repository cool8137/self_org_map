
import argparse
import mlflow
import mlflow.data.numpy_dataset
from mlflow.data.meta_dataset import MetaDataset
import numpy as np

from self_org_map.models.interface import SelfOrgMapConfig, SelfOrgMapModel
from self_org_map.models.registry import ModelRegistry, ModelType
from self_org_map.observers.impl.mlflow import MLflowObserver
from self_org_map.repos.dataset import LocalDatasetRepo

def data_prep_pipeline(data_name: str, num_data: int, num_feat: int) -> tuple[str, mlflow.data.numpy_dataset.NumpyDataset, str, np.ndarray]:
    """Create and save input data"""
    with mlflow.start_run(run_name=data_name) as run:
        input_data = np.random.random((num_data, num_feat))
        dataset_repo = LocalDatasetRepo()
        dataset_id = dataset_repo.save(input_data)
        dataset = mlflow.data.numpy_dataset.from_numpy(input_data, source=dataset_id)
        mlflow.log_input(dataset, context="training")
        mlflow.log_param("num_data", num_data)
        mlflow.log_param("num_feat", num_feat)
        mlflow.set_tag("dataset_id", dataset_id)
        mlflow.log_artifact(dataset_repo.dataset_path(dataset_id))
        print(f"Dataset registered in Run ID: {run.info.run_id}, Dataset ID: {dataset_id}")
        return dataset, dataset_id


def training_pipeline(experiment_name: str, dataset_id: str, dataset: mlflow.data.Dataset, run_name: str, model_type: ModelType, config: SelfOrgMapConfig):
    import tempfile
    import os
    import time
    
    dataset_repo = LocalDatasetRepo()
    input_data = dataset_repo.retrieve(dataset_id)
    
    with mlflow.start_run(run_name=run_name, nested=True) as run:
        mlflow.log_input(dataset, context="training")
        observer = MLflowObserver(
            experiment_name=experiment_name,
            run_name=run_name,
        )
        model: SelfOrgMapModel = ModelRegistry.factory(
            model_type=model_type,
            observer=observer,
        )
        
        start_time = time.time()
        model.train(input_data, config=config)
        end_time = time.time()
        runtime = end_time - start_time
        mlflow.log_metric("total_runtime_sec", runtime)
        print(f"Model {model_type} trained in {runtime:.4f} seconds.")
        
        # Save visualisation as artifact
        with tempfile.TemporaryDirectory() as tmp_dir:
            viz_path = os.path.join(tmp_dir, "som_visualisation.png")
            model.visualise(input_data=input_data, title=f"SOM: {model_type}", save_path=viz_path)
            observer.log_artifact(viz_path, artifact_path="visualisations")
            
        trained_map = model.get_map()
        print(f"Training complete. Map shape: {trained_map.shape}")
        return model

def main():
    parser = argparse.ArgumentParser(description="Self Organising Map Pipeline")
    parser.add_argument("--num-data", type=int, default=100, help="Number of training data points")
    parser.add_argument("--num-feat", type=int, default=3, help="Number of features in input data")
    parser.add_argument("--n-iterations", type=int, default=100, help="Maximum number of training iterations")
    parser.add_argument("--width", type=int, default=20, help="Width of the SOM grid")
    parser.add_argument("--height", type=int, default=20, help="Height of the SOM grid")
    parser.add_argument("--learning-rate", type=float, default=0.1, help="Initial learning rate")
    parser.add_argument("--model-type", type=str, default="all", 
                        choices=["all"] + [m.value for m in ModelType],
                        help="Model implementation to use")
    parser.add_argument("--experiment", type=str, default="self_org_map_experiments", help="MLflow experiment name")
    
    args = parser.parse_args()

    mlflow.set_experiment(args.experiment)

    # 1. Create Data
    dataset, dataset_id = data_prep_pipeline(
        f"create_dataset_n{args.num_data}", 
        num_data=args.num_data, 
        num_feat=args.num_feat
    )
    
    # 2. Configuration
    config = SelfOrgMapConfig(
        n_max_iterations=args.n_iterations,
        width=args.width,
        height=args.height,
        learning_rate_0=args.learning_rate
    )
    
    # 3. Train models
    model_types = [ModelType(args.model_type)] if args.model_type != "all" else list(ModelType)
    
    for model_type in model_types:
        print(f"\n--- Training Model: {model_type} ---")
        training_pipeline(
            experiment_name=args.experiment,
            dataset_id=dataset_id,
            dataset=dataset,
            run_name=f"{model_type}_SOM_Training",
            model_type=model_type,
            config=config
        )

if __name__ == "__main__":
    main()
