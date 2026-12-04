import os
from PIL import Image, UnidentifiedImageError
import logging

logger = logging.getLogger(__name__)

def validate_image_file(file_path: str, max_size_mb: int = 5) -> tuple[bool, str]:
    """
    Validates uploaded crop images to prevent system crashes.
    Checks: Max file size and image corruption.
    """
    # 1. File Size Check
    max_size_bytes = max_size_mb * 1024 * 1024
    if os.path.getsize(file_path) > max_size_bytes:
        msg = f"File exceeds maximum allowed size of {max_size_mb}MB."
        logger.warning(msg)
        return False, msg

    # 2. Image Corruption Check
    try:
        # Pillow's verify() catches broken headers and corrupted data chunks
        with Image.open(file_path) as img:
            img.verify()
    except UnidentifiedImageError:
        msg = "Uploaded file is not a valid image or is severely corrupted."
        logger.error(msg)
        return False, msg
    except Exception as e:
        msg = f"Image verification failed: {str(e)}"
        logger.error(msg)
        return False, msg

    return True, "Valid"