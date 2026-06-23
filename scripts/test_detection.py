import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as T
from transformers import AutoProcessor, CLIPSegForImageSegmentation
from typing import List, Tuple, Union
from dataclasses import dataclass
import logging
import time
import sympy  # New import for the polygon algorithm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DetectionConfig:
    """Configuration for object detection."""
    threshold: float = 0.5
    model_path: str = "CIDAS/clipseg-rd64-refined"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    min_area: int = 100

class ObjectDetector:
    def __init__(self, config: DetectionConfig = DetectionConfig()):
        """Initialize the object detector with the given configuration."""
        self.config = config
        self.processor = AutoProcessor.from_pretrained(config.model_path)
        self.model = CLIPSegForImageSegmentation.from_pretrained(config.model_path).to(config.device)
        self.model.eval()
        logger.info(f"Using device: {self.config.device}")

    def _get_segmentation_mask(self, image: Image.Image, texts: List[str]) -> List[torch.Tensor]:
        """Generate segmentation masks for the provided texts."""
        inputs = self.processor(
            text=texts,
            images=[image] * len(texts),
            padding=True,
            return_tensors="pt"
        ).to(self.config.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        masks = torch.sigmoid(logits).cpu()
        return [
            T.Resize((image.height, image.width))(mask.unsqueeze(0))[0] > self.config.threshold
            for mask in masks
        ]
    
    @staticmethod
    def appx_best_fit_ngon(mask_cv2: np.ndarray, n: int = 4) -> List[Tuple[int, int]]:
        """
        Given a mask in cv2 format (BGR image), compute an approximate best-fit n-gon.
        This method uses sympy to iteratively reduce the convex hull to n vertices.
        """
        # If the image is grayscale, convert it to BGR so that cv2.cvtColor works as expected.
        if len(mask_cv2.shape) == 2 or mask_cv2.shape[2] == 1:
            mask_cv2 = cv2.cvtColor(mask_cv2, cv2.COLOR_GRAY2BGR)
        
        mask_cv2_gray = cv2.cvtColor(mask_cv2, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(
            mask_cv2_gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return []
        # Use the first contour (or you could select the largest)
        hull = cv2.convexHull(contours[0])
        hull = np.array(hull).reshape((len(hull), 2))

        # Convert points to sympy Point objects
        sympy_hull = [sympy.Point(int(pt[0]), int(pt[1])) for pt in hull]

        # Iteratively reduce the number of vertices until we have n vertices
        while len(sympy_hull) > n:
            best_candidate = None

            # Iterate over all edges in the hull
            for edge_idx_1 in range(len(sympy_hull)):
                edge_idx_2 = (edge_idx_1 + 1) % len(sympy_hull)
                adj_idx_1 = (edge_idx_1 - 1) % len(sympy_hull)
                adj_idx_2 = (edge_idx_1 + 2) % len(sympy_hull)

                edge_pt_1 = sympy_hull[edge_idx_1]
                edge_pt_2 = sympy_hull[edge_idx_2]
                adj_pt_1 = sympy_hull[adj_idx_1]
                adj_pt_2 = sympy_hull[adj_idx_2]

                # Construct a sub-polygon for checking interior angles
                try:
                    subpoly = sympy.Polygon(adj_pt_1, edge_pt_1, edge_pt_2, adj_pt_2)
                except Exception:
                    continue

                # Retrieve interior angles at the edge points
                try:
                    angle1 = subpoly.angles[edge_pt_1]
                    angle2 = subpoly.angles[edge_pt_2]
                except Exception:
                    continue

                # Ensure that the sum of adjacent interior angles is more than 180°
                if float(angle1 + angle2) <= np.pi:
                    continue

                # Compute the intersection of the extensions of the adjacent edges
                adj_edge_1 = sympy.Line(adj_pt_1, edge_pt_1)
                adj_edge_2 = sympy.Line(edge_pt_2, adj_pt_2)
                intersect_list = adj_edge_1.intersection(adj_edge_2)
                if not intersect_list:
                    continue
                intersect = intersect_list[0]

                # Calculate the area of the triangle that would be added
                area = float(sympy.Triangle(edge_pt_1, intersect, edge_pt_2).area)
                # Select the candidate with the minimal added area
                if best_candidate and best_candidate[1] < area:
                    continue

                # Form a new candidate hull: replace edge_pt_1 with the intersection and remove edge_pt_2
                candidate_hull = list(sympy_hull)
                candidate_hull[edge_idx_1] = intersect
                del candidate_hull[edge_idx_2]
                best_candidate = (candidate_hull, area)

            if not best_candidate:
                raise ValueError("Could not find the best fit n-gon!")
            sympy_hull = best_candidate[0]

        # Convert sympy Points back to integer tuples
        final_hull = [(int(pt.x), int(pt.y)) for pt in sympy_hull]
        return final_hull

    def detect_objects(
        self,
        image_input: Union[Image.Image, str],
        texts: List[str],
        draw_results: bool = True
    ) -> Tuple[np.ndarray, List[np.ndarray], List[List[Tuple[int, int]]]]:
        """
        Detect objects in the image and return:
          - the result image with drawn polygons,
          - a list of processed binary masks, and
          - a list of n–point polygon coordinates for each detected object.
        """
        if isinstance(image_input, str):
            image = Image.open(image_input).convert("RGB")
        else:
            image = image_input.convert("RGB")

        start_time = time.time()
        binary_masks = self._get_segmentation_mask(image, texts)
        detection_time = time.time() - start_time
        logger.info(f"Detection time: {detection_time:.2f} seconds")

        result = np.array(image)
        processed_masks = []
        polygons = []

        for mask in binary_masks:
            # Convert boolean mask to uint8 (0 or 255)
            mask_np = mask.numpy().astype(np.uint8) * 255

            # Remove small contours (noise)
            contours, _ = cv2.findContours(mask_np.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) < self.config.min_area:
                    cv2.drawContours(mask_np, [cnt], -1, 0, -1)

            processed_masks.append(mask_np)
            contours, _ = cv2.findContours(mask_np.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                polygons.append([])
                continue

            # Convert mask to BGR for the appx_best_fit_ngon function
            mask_bgr = cv2.cvtColor(mask_np, cv2.COLOR_GRAY2BGR)
            try:
                poly_points = self.appx_best_fit_ngon(mask_bgr, n=4)
            except Exception as e:
                logger.warning(f"Polygon approximation failed: {e}")
                poly_points = []

            polygons.append(poly_points)
            
            if draw_results and poly_points:
                pts = np.array(poly_points, np.int32).reshape((-1, 1, 2))
                cv2.polylines(result, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                # Overlay the mask (converted to RGB) with transparency
                overlay = cv2.cvtColor(mask_np, cv2.COLOR_GRAY2RGB)
                result = cv2.addWeighted(result, 1, overlay, 0.3, 0)

        return result, processed_masks, polygons

def visualize_results(result_image: np.ndarray):
    """Visualize detection results using matplotlib."""
    plt.figure(figsize=(12, 8))
    plt.imshow(result_image)
    plt.axis("off")
    plt.show()

# Example usage
if __name__ == "__main__":
    config = DetectionConfig(
        threshold=0.5,
        model_path="models/clipseg",  # Update this path as needed.
        min_area=1000,
    )

    detector = ObjectDetector(config)
    image_path = "bed.jpg"
    objects_to_detect = ["bed"]
    result_image, masks, polygons = detector.detect_objects(image_input=image_path, texts=objects_to_detect)

    print("Polygon Coordinates:")
    for i, poly in enumerate(polygons):
        print(f"Object {i + 1} ({objects_to_detect[i]}): {poly}")

    visualize_results(result_image)
