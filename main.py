from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import cv2
from PIL import Image
import io
import base64
from typing import List
from detection import DetectionConfig, ObjectDetector

app = FastAPI()
config = DetectionConfig(
    threshold=0.5,
    model_path="clipseg-rd64-refined/",
    min_area=1000,
)
detector = ObjectDetector(config)

@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    texts: List[str] = ["bed"],
    mode: str = "polygon",
):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    if mode == "polygon":
        result_image, masks, bounding_boxes = detector.detect_objects_polygon(
            image=image,
            texts=texts,
            draw_results=False
        )
    elif mode == "rectangle":
        result_image, masks, bounding_boxes = detector.detect_objects_rectangle(
            image=image,
            texts=texts,
            draw_results=False
        )
    else:
        raise ValueError("Invalid detection mode")

    
    _, buffer = cv2.imencode('.jpg', cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
    img_str = base64.b64encode(buffer).decode('utf-8')
    
    return JSONResponse(content={
        "bounding_boxes": bounding_boxes,
        "labels": texts,
        "processed_image": img_str
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
