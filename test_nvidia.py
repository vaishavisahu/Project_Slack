import requests
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get API key from environment
api_key = os.getenv('NVIDIA_API_KEY')

print("🚀 Testing NVIDIA API connection...")

response = requests.post(
    "https://integrate.api.nvidia.com/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    },
    json={
        "model": "nvidia/nemotron-3-nano-30b-a3b",
        "messages": [{"role": "user", "content": "Say hello!"}],
        "max_tokens": 50
    }
)

if response.status_code == 200:
    print("✅ SUCCESS! NVIDIA is working!")
    print(response.json()['choices'][0]['message']['content'])
else:
    print(f"❌ Error: {response.status_code}")
    print(response.json())