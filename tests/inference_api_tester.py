import requests
import os
import json

API_URL = "http://127.0.0.1:5000/api/analyze_image"
TEST_IMAGE_PATH = "sample_leaf.jpg"

def create_dummy_image():
    """Creates a temporary dummy image if one doesn't exist."""
    from PIL import Image
    if not os.path.exists(TEST_IMAGE_PATH):
        img = Image.new('RGB', (300, 300), color = 'green')
        img.save(TEST_IMAGE_PATH)

def test_upload_api():
    create_dummy_image()
    
    print(f"Testing POST {API_URL}...")
    try:
        with open(TEST_IMAGE_PATH, 'rb') as img_file:
            files = {'image': (TEST_IMAGE_PATH, img_file, 'image/jpeg')}
            response = requests.post(API_URL, files=files)
            
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            print("Response JSON:")
            print(json.dumps(response.json(), indent=4))
        else:
            print(f"Failed. Output: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("Connection Refused: Is the Flask server running on port 5000?")
    finally:
        # Cleanup dummy image
        if os.path.exists(TEST_IMAGE_PATH):
            os.remove(TEST_IMAGE_PATH)

if __name__ == "__main__":
    test_upload_api()