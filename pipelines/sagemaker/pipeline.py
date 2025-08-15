"""
SageMaker Pipeline definition for batch ML
"""
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, CreateModelStep
from sagemaker.workflow.parameters import ParameterString, ParameterInteger
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.processing import ProcessingInput, ProcessingOutput, Processor
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
import boto3
import sagemaker

def create_pipeline(
    pipeline_name: str,
    role: str,
    bucket: str,
    region: str = "us-east-1"
):
    """Create batch ML pipeline"""
    
    # Parameters
    processing_instance_type = ParameterString(
        name="ProcessingInstanceType",
        default_value="ml.m5.xlarge"
    )
    training_instance_type = ParameterString(
        name="TrainingInstanceType",
        default_value="ml.m5.2xlarge"
    )
    model_approval_status = ParameterString(
        name="ModelApprovalStatus",
        default_value="PendingManualApproval"
    )
    
    # Processing step for feature engineering
    processor = Processor(
        image_uri=f"{account_id}.dkr.ecr.{region}.amazonaws.com/ml-processing:latest",
        role=role,
        instance_count=1,
        instance_type=processing_instance_type,
        base_job_name="feature-engineering"
    )
    
    processing_step = ProcessingStep(
        name="FeatureEngineering",
        processor=processor,
        inputs=[
            ProcessingInput(
                source=f"s3://{bucket}/data/raw/",
                destination="/opt/ml/processing/input"
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="train",
                source="/opt/ml/processing/output/train",
                destination=f"s3://{bucket}/data/processed/train/"
            ),
            ProcessingOutput(
                output_name="test",
                source="/opt/ml/processing/output/test",
                destination=f"s3://{bucket}/data/processed/test/"
            )
        ],
        code="src/feature_engineering/process.py"
    )
    
    # Training step
    estimator = Estimator(
        image_uri=f"{account_id}.dkr.ecr.{region}.amazonaws.com/ml-training:latest",
        role=role,
        instance_count=1,
        instance_type=training_instance_type,
        base_job_name="model-training",
        hyperparameters={
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001
        }
    )
    
    training_step = TrainingStep(
        name="TrainModel",
        estimator=estimator,
        inputs={
            "train": TrainingInput(
                s3_data=processing_step.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri
            )
        }
    )
    
    # Model registration
    register_model_step = RegisterModel(
        name="RegisterModel",
        estimator=estimator,
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["application/json"],
        response_types=["application/json"],
        inference_instances=["ml.m5.large", "ml.m5.xlarge"],
        transform_instances=["ml.m5.xlarge"],
        model_package_group_name="batch-ml-models",
        approval_status=model_approval_status
    )
    
    # Create pipeline
    pipeline = Pipeline(
        name=pipeline_name,
        parameters=[
            processing_instance_type,
            training_instance_type,
            model_approval_status
        ],
        steps=[
            processing_step,
            training_step,
            register_model_step
        ]
    )
    
    return pipeline

if __name__ == "__main__":
    import os
    
    # Get configuration from environment
    role = os.environ["SAGEMAKER_ROLE"]
    bucket = os.environ["S3_BUCKET"]
    
    # Create and execute pipeline
    pipeline = create_pipeline(
        pipeline_name="batch-ml-pipeline",
        role=role,
        bucket=bucket
    )
    
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
