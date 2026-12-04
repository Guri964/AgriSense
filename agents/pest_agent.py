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

            return {
                "agent": "pest_agent",
                "disease_class": disease_name,
                "confidence_score": round(confidence, 4),
                "risk_level": risk_level,
                "recommended_action": action,
                "heatmap_path": out_heatmap_path,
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