import boto3
import json
from botocore.exceptions import ClientError

def test_nova_models():
    """Test different Nova model IDs"""
    
    # Model IDs to test
    models_to_test = [
        "us.amazon.nova-lite-v1:0",
        "amazon.nova-lite-v1:0", 
        "amazon.nova-micro-v1:0",
        "us.amazon.nova-micro-v1:0",
        "amazon.nova-pro-v1:0",
        "us.amazon.nova-pro-v1:0"
    ]
    
    try:
        session = boto3.Session(profile_name='default')
        client = session.client('bedrock-runtime', region_name='us-east-1')
        
        for model_id in models_to_test:
            try:
                print(f"\n🧪 Testing model: {model_id}")
                
                request_body = {
                    "schemaVersion": "messages-v1",
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"text": "Hello"}]
                        }
                    ],
                    "inferenceConfig": {
                        "maxTokens": 50,
                        "temperature": 0.1
                    }
                }
                
                response = client.invoke_model(
                    modelId=model_id,
                    body=json.dumps(request_body),
                    contentType="application/json"
                )
                
                response_body = json.loads(response['body'].read())
                result = response_body['output']['message']['content'][0]['text']
                
                print(f"✅ SUCCESS: {model_id}")
                print(f"Response: {result}")
                return model_id  # Return the working model
                
            except ClientError as e:
                error_code = e.response['Error']['Code']
                print(f"❌ FAILED: {model_id} - {error_code}")
                
            except Exception as e:
                print(f"❌ ERROR: {model_id} - {str(e)}")
        
        print("\n❌ No working Nova models found")
        return None
        
    except Exception as e:
        print(f"❌ Client creation failed: {e}")
        return None

if __name__ == "__main__":
    working_model = test_nova_models()
    if working_model:
        print(f"\n🎉 Use this model ID in your code: {working_model}")
