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
    print("✅ SUCCESS! NVIDIA Chat API is working!")
    print(response.json()['choices'][0]['message']['content'])
else:
    print(f"❌ Error: {response.status_code}")
    print(f"Response text: {response.text}")
    try:
        print(f"Response JSON: {response.json()}")
    except:
        print("(Could not parse response as JSON)")

print("\n" + "=" * 60)
print("🧪 Testing NVIDIA Embeddings API (nvolve-40k)")
print("=" * 60)
print("This converts text into vectors (numbers) for RAG search!")

# Test embeddings API
# Try different endpoints and models to find what works
test_text = "The club is hosting an event in October."

# Try 1: Same endpoint as chat, with nvolve-40k (as per your plan)
print("Trying: integrate.api.nvidia.com with nvolve-40k...")
response = requests.post(
    "https://integrate.api.nvidia.com/v1/embeddings",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    },
    json={
        "model": "nvidia/nvolve-40k",
        "input": test_text
    }
)

# If that doesn't work, try nv-embed-v1
if response.status_code != 200:
    print(f"First attempt failed ({response.status_code}), trying nv-embed-v1...")
    response = requests.post(
        "https://integrate.api.nvidia.com/v1/embeddings",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": "nvidia/nv-embed-v1",
            "input": test_text
        }
    )

if response.status_code == 200:
    embedding = response.json()['data'][0]['embedding']
    print("✅ SUCCESS! Embeddings API is working!")
    print(f"Text: '{test_text}'")
    print(f"Embedding dimension: {len(embedding)} numbers")
    print(f"First 5 values: {embedding[:5]}")
    print(f"Last 5 values: {embedding[-5:]}")
    print("\n💡 This vector represents the meaning of your text!")
    print("   Similar texts will have similar vectors, which helps us find relevant documents!")
else:
    print(f"❌ Error: {response.status_code}")
    print(f"Response text: {response.text}")
    try:
        print(f"Response JSON: {response.json()}")
    except:
        print("(Could not parse response as JSON)") 