import os
import json
import time
import logging
import traceback
from typing import Dict, Any

import torch
from torchvision import transforms
from PIL import Image

from ml.model import PlantDiseaseModel
from ml.gradcam import GradCAM, apply_heatmap

logger = logging.getLogger(__name__)

# Crop derivation for the AI-detected crop workflow (approved feature).
# Maps known class-name prefixes from models/classes.json to display crops.
# NOTE: this only *interprets* label strings — the model and class mapping
# are untouched.
CROP_PREFIX_MAP = {
    "Pepper__bell": "Pepper (Bell)",
    "Potato": "Potato",
    "Tomato": "Tomato",
}


def derive_crop(disease_class):
    """Derive the crop from a disease-class label produced by the 15-class model.

    Returns (crop, supported):
      * ("Tomato", True)       for e.g. "Tomato_Late_blight"
      * ("Potato", True)       for e.g. "Potato___Early_blight"
      * ("Pepper (Bell)", True) for e.g. "Pepper__bell___Bacterial_spot"
      * (None, False)          when the label carries no usable crop information
        (e.g. "Unknown_Disease") — callers then fall back to manual crop entry.
    Generic fallback: any "<Crop>___<Disease>" style label derives its head.
    """
    if not disease_class or not isinstance(disease_class, str):
        return None, False
    label = disease_class.strip()
    if not label or label == "Unknown_Disease":
        return None, False
    for prefix, crop in CROP_PREFIX_MAP.items():
        if label.startswith(prefix):
            rest = label[len(prefix):]
            # Require a separator boundary ("Tomato_..." / "Potato___...").
            if not rest or rest[0] == "_":
                return crop, True
    if "___" in label:
        head, _sep, tail = label.partition("___")
        if head and tail and " " not in head:
            return head, True
    return None, False

class PestDetectionAgent:
    """
    Agent 2 — Pest & Disease Detection Agent
    Handles image inference, GradCAM generation, and Risk Mapping.
    """

    def __init__(
        self,
        model_path: str = "models/efficientnet_plant.pth",
        class_map_path: str = "models/classes.json"
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        logger.info(f"PestDetectionAgent initialized using device: {self.device}")

        # Load classes
        try:
            with open(class_map_path, "r") as f:
                self.classes = json.load(f)

            logger.info(f"Loaded {len(self.classes)} classes")

        except Exception as e:
            logger.error(f"Failed to load classes.json: {e}")
            self.classes = [f"Class_{i}" for i in range(38)]
            self.classes[0] = "Wheat___Yellow_Rust"

        # Load model
        self.model = PlantDiseaseModel(
            num_classes=len(self.classes)
        ).to(self.device)

        try:
            if os.path.exists(model_path):
                self.model.load_state_dict(
                    torch.load(
                        model_path,
                        map_location=self.device
                    )
                )
                logger.info(f"Model weights loaded from {model_path}")
            else:
                logger.error(f"Model file not found: {model_path}")

        except Exception as e:
            logger.error(f"Failed to load model weights: {e}")

        self.model.eval()

        # GradCAM
        self.grad_cam = GradCAM(
            self.model,
            self.model.base_model.features[-1]
        )

        self.transform = transforms.Compose([
            transforms.Resize((300, 300)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def _map_risk_level(
        self,
        disease_name: str,
        confidence: float
    ) -> tuple:

        # Healthy crops should never be high risk
        if "healthy" in disease_name.lower():
            return (
                "Low",
                "Crop appears healthy. Continue routine monitoring."
            )

        conf_pct = confidence * 100

        if conf_pct >= 85:
            return (
                "Critical",
                "Immediate treatment + SMTP alert triggered"
            )

        elif conf_pct >= 65:
            return (
                "High",
                "Treatment recommended within 48 hours"
            )

        elif conf_pct >= 45:
            return (
                "Moderate",
                "Monitor closely, optional treatment"
            )

        else:
            return (
                "Low / Uncertain",
                "Re-upload clearer image recommended"
            )

    def process(self, image_path: str) -> Dict[str, Any]:

        start_time = time.time()
        input_tensor = None
        outputs = None
        cam = None

        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")

            image = Image.open(image_path).convert("RGB")
            
            input_tensor = (
                self.transform(image)
                .unsqueeze(0)
                .to(self.device)
            )

            # ===============================
            # MODEL PREDICTION
            # ===============================
            with torch.no_grad():
                outputs = self.model(input_tensor)

                probabilities = torch.nn.functional.softmax(
                    outputs,
                    dim=1
                )[0]

                class_idx = torch.argmax(
                    probabilities
                ).item()

                confidence = probabilities[
                    class_idx
                ].item()

            # Safety checks
            if class_idx >= len(self.classes):
                raise IndexError(
                    f"class_idx={class_idx} exceeds classes length={len(self.classes)}"
                )

            disease_name = self.classes[class_idx]

            logger.error(f"PEST DEBUG - CLASS IDX: {class_idx}, DISEASE: {disease_name}, CONFIDENCE: {confidence}")

            # ===============================
            # GRADCAM - Wrapped to prevent crashes
            # ===============================
            out_heatmap_path = image_path # Fallback to original image if heatmap fails
            try:
                cam, _ = self.grad_cam.generate(
                    input_tensor,
                    class_idx
                )

                # Fix: Safely split extension regardless of string case (e.g., .JPG vs .jpg)
                base, ext = os.path.splitext(image_path)
                out_heatmap_path = f"{base}_heatmap{ext}" if ext else f"{base}_heatmap.jpg"

                apply_heatmap(
                    image_path,
                    cam,
                    out_heatmap_path
                )
            except Exception as grad_e:
                logger.warning(f"GradCAM heatmap generation failed: {grad_e}")
                # We intentionally don't raise here so the user still gets the disease output!

            # ===============================
            # RISK LOGIC
            # ===============================
            risk_level, action = self._map_risk_level(
                disease_name,
                confidence
            )

            latency_ms = int(
                (time.time() - start_time) * 1000
            )

            # AI-detected crop workflow: derive the crop from the predicted class.
            detected_crop, crop_supported = derive_crop(disease_name)

            return {
                "agent": "pest_agent",
                "disease_class": disease_name,
                "confidence_score": round(confidence, 4),
                "risk_level": risk_level,
                "recommended_action": action,
                "heatmap_path": out_heatmap_path,
                "crop_detected": detected_crop,
                "crop_supported": crop_supported,
                "latency_ms": latency_ms
            }

        except Exception as e:
            logger.error(f"PEST AGENT ERROR:\n{traceback.format_exc()}")

            return {
                "agent": "pest_agent",
                "disease_class": "Unknown_Disease",
                "confidence_score": 0.0,
                "risk_level": "Unknown",
                "recommended_action": "Unable to analyze image.",
                "crop_detected": None,
                "crop_supported": False,
                "error": str(e),
                "latency_ms": int((time.time() - start_time) * 1000)
            }
        
        finally:
            # ===============================
            # CRITICAL FIX: MEMORY LEAK CLEANUP
            # ===============================
            # This prevents the "working nice but now says Unknown Disease again" problem
            # by clearing lingering tensors from the GPU that eventually cause CUDA OOM.
            if 'input_tensor' in locals() and input_tensor is not None:
                del input_tensor
            if 'outputs' in locals() and outputs is not None:
                del outputs
            if 'cam' in locals() and cam is not None:
                del cam
                
            if torch.cuda.is_available():
                torch.cuda.empty_cache()