import os
from dotenv import load_dotenv
from transformers import AutoProcessor, CLIPSegForImageSegmentation
import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as T
import logging
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
import io

load_dotenv()


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def read_image(image_path: str) -> Image.Image:
    try:
        image = Image.open(image_path).convert("RGB")
        return image
    except Exception as e:
        logger.error(f"Error reading image: {e}")


def inference_model(image, object_list, config):
    processor = AutoProcessor.from_pretrained(config["model_path"], token=config["token"])
    model = CLIPSegForImageSegmentation.from_pretrained(config["model_path"], token=config["token"]).to(config["device"])
    model.eval()

    inputs = processor(
        text=object_list,
        images=[image] * len(object_list),
        padding=True,
        return_tensors="pt",
    ).to(config["device"])

    with torch.no_grad():
        outputs = model(**inputs)

    return torch.sigmoid(outputs.logits).cpu()


def filter_masks(raw_masks, image, config):
    cleaned_masks = []
    for mask in raw_masks:
        mask_resized = T.Resize((image.height, image.width))(mask.unsqueeze(0))[0]
        bin_mask = (mask_resized > config["threshold"]).numpy().astype(np.uint8)

        contours, _ = cv2.findContours(bin_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cleaned = np.zeros_like(bin_mask)
        for cnt in contours:
            if cv2.contourArea(cnt) >= config["min_area"]:
                cv2.drawContours(cleaned, [cnt], -1, 1, -1)

        cleaned_masks.append(cleaned.astype(bool))

    cleaned_tensors = torch.stack([torch.from_numpy(mask) for mask in cleaned_masks], dim=0)
    cleaned_tensor = torch.sum(cleaned_tensors, dim=0)
    cleaned_tensor = (cleaned_tensor > 0).to(torch.int8)

    return cleaned_tensor


def tile_mask_with_squares(mask: torch.Tensor, square_size: int) -> torch.Tensor:
    H, W = mask.shape
    tiled_mask = torch.zeros((H, W), dtype=torch.bool, device=mask.device)

    for i in range(0, H, square_size):
        for j in range(0, W, square_size):
            i_end = min(i + square_size, H)
            j_end = min(j + square_size, W)

            if mask[i:i_end, j:j_end].all():
                tiled_mask[i:i_end, j:j_end] = True

    return tiled_mask


app = FastAPI()

@app.post("/segment")
async def segment_image(
    file: UploadFile,
    objects_to_detect: str = Form(...),
    threshold: float = Form(0.5),
    min_area: int = Form(100),
    square_size: int = Form(12),
):
    try:
        config = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "model_path": os.getenv("MODEL_PATH", "./clipseg-rd64-refined"),
            "token": os.getenv("HF_TOKEN"),
            "threshold": threshold,
            "min_area": min_area,
            "square_size": square_size,
        }

        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        objects_list = objects_to_detect.split(",")

        segmented_masks = inference_model(image, objects_list, config)
        filter_segment_mask = filter_masks(segmented_masks, image, config)
        filter_segment_mask = (~filter_segment_mask.bool()).int()
        tile_mask = tile_mask_with_squares(filter_segment_mask, config["square_size"])

        return JSONResponse(
            content={
                "tile_mask_shape": tile_mask.shape,
                "tile_mask": tile_mask.tolist(),
            }
        )
    except Exception as e:
        logger.error(f"Error during segmentation: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)
