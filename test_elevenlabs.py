import os
from dotenv import load_dotenv
import requests

load_dotenv()
api_key = os.getenv("ELEVEN_LABS_API_KEY")

url = "https://api.elevenlabs.io/v1/user"
headers = {
    "xi-api-key": api_key
}

response = requests.get(url, headers=headers)
print(f"Status Code: {response.status_code}")
print(f"Response: {response.text}")
