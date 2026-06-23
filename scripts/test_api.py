import requests
import time

url = "https://clipseg-with-model-2-875374352674.us-central1.run.app/detect"
image_path = "./bed.jpg"
texts = ["bed"]

for i in range(5):
    start_time = time.time()
    
    # Send request
    response = requests.post(
        url,
        files={"file": open(image_path, "rb")},
        data={"texts": texts}
    )
    
    elapsed_time = time.time() - start_time
    print(f"Request {i+1} took {elapsed_time:.2f} seconds")

    # Process response
    if response.status_code == 200:
        result = response.json()
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
    
    print("-" * 50)
