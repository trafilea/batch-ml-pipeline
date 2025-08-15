terraform {
  required_version = ">= 1.0"
  
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 4.0"
    }
  }
  
  backend "s3" {
    # Configure your backend
  }
}

provider "aws" {
  region = var.aws_region
}

module "sagemaker" {
  source = "./modules/sagemaker"
  
  project_name = var.project_name
  environment  = var.environment
  
  training_instance_type = var.training_instance_type
  inference_instance_type = var.inference_instance_type
}

module "dynamodb" {
  source = "./modules/dynamodb"
  
  project_name = var.project_name
  environment  = var.environment
  
  enable_pitr = var.environment == "prod"
  enable_autoscaling = true
}

module "s3" {
  source = "./modules/s3"
  
  project_name = var.project_name
  environment  = var.environment
  
  versioning_enabled = true
  lifecycle_rules_enabled = true
}

module "lambda" {
  source = "./modules/lambda"
  
  project_name = var.project_name
  environment  = var.environment
  
  function_name = "${var.project_name}-batch-inference"
  runtime = "python3.9"
  memory_size = 1024
  timeout = 900
}
