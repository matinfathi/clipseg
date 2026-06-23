import torch
import numpy as np
import cv2
import sympy
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as T
from transformers import AutoProcessor, CLIPSegForImageSegmentation
from typing import List, Tuple
from dataclasses import dataclass
import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DetectionConfig:
    """Configuration for object detection"""

    threshold: float = 0.5
    model_path: str = "CIDAS/clipseg-rd64-refined"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    min_area: int = 100


class ObjectDetector:
    def __init__(self, config: DetectionConfig = DetectionConfig()):
        """Initialize the object detector with given configuration"""
        self.config = config
        self.processor = AutoProcessor.from_pretrained(config.model_path)
        self.model = CLIPSegForImageSegmentation.from_pretrained(config.model_path).to(config.device)
        self.model.eval()
        logger.info(f"Using device: {self.config.device}")

    def _get_segmentation_mask(self, image: Image.Image, texts: List[str]) -> List[torch.Tensor]:
        """Generate segmentation masks for given texts"""
        inputs = self.processor(text=texts, images=[image] * len(texts), padding=True, return_tensors="pt").to(
            self.config.device
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        masks = torch.sigmoid(logits).cpu()

        return [T.Resize((image.height, image.width))(mask.unsqueeze(0))[0] > self.config.threshold for mask in masks]

    @staticmethod
    def _approximate_polygon(mask: np.ndarray, n_vertices: int = 4) -> List[Tuple[int, int]]:
        """Approximate the mask with an n-sided polygon"""
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
        contours, _ = cv2.findContours(mask_gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            raise ValueError("No contours found in mask")

        hull = cv2.convexHull(contours[0])
        hull_points = [sympy.Point(*pt[0]) for pt in hull]

        while len(hull_points) > n_vertices:
            best_reduction = None

            for i in range(len(hull_points)):
                p1 = hull_points[i]
                p2 = hull_points[(i + 1) % len(hull_points)]
                prev = hull_points[i - 1]
                next_p = hull_points[(i + 2) % len(hull_points)]

                polygon = sympy.Polygon(prev, p1, p2, next_p)
                angles = polygon.angles[p1] + polygon.angles[p2]

                if sympy.N(angles) <= sympy.pi:
                    continue

                l1 = sympy.Line(prev, p1)
                l2 = sympy.Line(p2, next_p)
                intersection = l1.intersection(l2)[0]
                area = sympy.N(sympy.Triangle(p1, intersection, p2).area)

                if not best_reduction or best_reduction[1] > area:
                    new_points = hull_points.copy()
                    new_points[i] = intersection
                    del new_points[(i + 1) % len(hull_points)]
                    best_reduction = (new_points, area)

            if not best_reduction:
                break

            hull_points = best_reduction[0]

        return [(int(p.x), int(p.y)) for p in hull_points]

    def detect_objects_polygon(
        self, image: Image.Image, texts: List[str], draw_results: bool = True
    ) -> Tuple[np.ndarray, List[np.ndarray], List[List[Tuple[int, int]]]]:
        """Detect objects in the image and return bounding box coordinates"""
        image = image.convert("RGB")
        start_time = time.time()
        binary_masks = self._get_segmentation_mask(image, texts)
        detection_time = time.time() - start_time
        logger.info(f"Detection time: {detection_time:.2f} seconds")

        result = np.array(image)
        processed_masks = []
        bounding_boxes = []

        for mask in binary_masks:
            mask_np = mask.numpy().astype(np.uint8) * 255

            contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < self.config.min_area:
                    cv2.drawContours(mask_np, [contour], -1, 0, -1)

            mask_rgb = cv2.cvtColor(mask_np, cv2.COLOR_GRAY2RGB)
            processed_masks.append(mask_np)

            box_points: List[Tuple[int, int]] = []
            try:
                start_polygon_time = time.time()
                polygon = self._approximate_polygon(mask_rgb, n_vertices=4)
                polygon_time = time.time() - start_polygon_time
                logger.info(f"Polygon drawing time: {polygon_time:.2f} seconds")
                box_points = polygon
            except Exception as _:
                contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    rect = cv2.minAreaRect(largest_contour)
                    box = cv2.boxPoints(rect)
                    box_points = [tuple(map(int, point)) for point in box]

            bounding_boxes.append(box_points)

            if draw_results and box_points:
                if len(box_points) == 4:
                    pts = np.array(box_points, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(result, [pts], True, (0, 255, 0), 2)
                elif len(box_points) > 0:
                    box_array = np.array(box_points, np.int32).reshape((-1, 1, 2))
                    cv2.drawContours(result, [box_array], 0, (0, 255, 0), 2)

                result = cv2.addWeighted(result, 1, cv2.cvtColor(mask_np, cv2.COLOR_GRAY2RGB), 0.3, 0)

        return result, processed_masks, bounding_boxes

    def detect_objects_rectangle(
        self, image: Image.Image, texts: List[str], draw_results: bool = True
    ) -> Tuple[np.ndarray, List[np.ndarray], List[List[Tuple[int, int]]]]:
        """Detect objects in the image and return bounding box coordinates"""
        image = image.convert("RGB")
        start_time = time.time()
        binary_masks = self._get_segmentation_mask(image, texts)
        detection_time = time.time() - start_time
        logger.info(f"Detection time: {detection_time:.2f} seconds")

        start_drawing = time.time()

        result = np.array(image)
        processed_masks = []
        bounding_boxes = []

        for mask in binary_masks:
            mask_np = mask.numpy().astype(np.uint8) * 255

            contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < self.config.min_area:
                    cv2.drawContours(mask_np, [contour], -1, 0, -1)

            processed_masks.append(mask_np)

            contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                bounding_boxes.append([])
                continue
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            bounding_boxes.append([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])

            if draw_results:
                cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
                result = cv2.addWeighted(result, 1, cv2.cvtColor(mask_np, cv2.COLOR_GRAY2RGB), 0.3, 0)

        draw_time = time.time() - start_drawing
        logger.info(f"Drawing time: {draw_time:.2f} seconds")

        return result, processed_masks, bounding_boxes


def visualize_results(result_image: np.ndarray):
    """Visualize detection results"""
    plt.figure(figsize=(12, 8))
    plt.imshow(result_image)
    plt.axis("off")
    plt.show()


# Example usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Object Detection with CLIPSeg")
    parser.add_argument(
        "--mode",
        type=str,
        default="polygon",
        choices=["polygon", "rectangle"],
        help="Detection mode: polygon or rectangle",
    )
    args = parser.parse_args()

    config = DetectionConfig(
        threshold=0.5,
        model_path="models/clipseg",
        min_area=1000,
    )

    detector = ObjectDetector(config)

    image_path = "data/hospital_room.jpg"
    image = Image.open(image_path)

    objects_to_detect = ["chair", "bed"]

    if args.mode == "polygon":
        result_image, masks, bounding_boxes = detector.detect_objects_polygon(image=image, texts=objects_to_detect)
    elif args.mode == "rectangle":
        result_image, masks, bounding_boxes = detector.detect_objects_rectangle(image=image, texts=objects_to_detect)
    else:
        raise ValueError("Invalid detection mode")

    print("Bounding Box Coordinates:")
    for i, box in enumerate(bounding_boxes):
        print(f"Object {i + 1} ({objects_to_detect[i]}): {box}")

    visualize_results(result_image)
