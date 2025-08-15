"""
Lambda function for batch inference
"""
import json
import boto3
import pandas as pd
from datetime import datetime
import os
import logging

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3_client = boto3.client('s3')
sagemaker_runtime = boto3.client('sagemaker-runtime')
dynamodb = boto3.resource('dynamodb')

def lambda_handler(event, context):
    """
    Perform batch inference on new data
    """
    
    # Configuration
    endpoint_name = os.environ['SAGEMAKER_ENDPOINT']
    table_name = os.environ['DYNAMODB_TABLE']
    bucket = os.environ['S3_BUCKET']
    
    # Get input data location from event
    input_key = event.get('input_key', f'data/inference/{datetime.now().strftime("%Y%m%d")}/input.parquet')
    
    try:
        # Load data from S3
        obj = s3_client.get_object(Bucket=bucket, Key=input_key)
        df = pd.read_parquet(obj['Body'])
        
        # Prepare for inference
        predictions = []
        batch_size = 100
        
        for i in range(0, len(df), batch_size):
            batch = df.iloc[i:i+batch_size]
            
            # Call SageMaker endpoint
            response = sagemaker_runtime.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType='application/json',
                Body=batch.to_json(orient='records')
            )
            
            # Parse predictions
            result = json.loads(response['Body'].read())
            predictions.extend(result['predictions'])
        
        # Store predictions in DynamoDB
        table = dynamodb.Table(table_name)
        timestamp = datetime.now().isoformat()
        
        with table.batch_writer() as batch:
            for idx, pred in enumerate(predictions):
                batch.put_item(
                    Item={
                        'id': str(df.iloc[idx]['id']),
                        'prediction': pred,
                        'timestamp': timestamp,
                        'model_version': result.get('model_version', 'unknown')
                    }
                )
        
        # Save predictions to S3
        output_key = f'data/predictions/{datetime.now().strftime("%Y%m%d")}/predictions.parquet'
        df['prediction'] = predictions
        df.to_parquet(f's3://{bucket}/{output_key}')
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'message': 'Batch inference completed',
                'predictions_count': len(predictions),
                'output_location': f's3://{bucket}/{output_key}'
            })
        }
        
    except Exception as e:
        logger.error(f"Error in batch inference: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }
