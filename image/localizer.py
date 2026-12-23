import os

import numpy as np
from PIL import Image, ImageOps

from backend.image.detector import detect_image


def generate_image_evidence(file_path, baseline_score, grid_size=3):
    """
    Measures regional influence using occlusion sensitivity.

    Uses temporary in-memory images instead of saving PNG files.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError("Image file not found")

    with Image.open(file_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")

    width, height = image.size

    regions = []
    influence_values = []

    # Use one reusable image buffer.
    image_array = np.asarray(image).copy()

    for row in range(grid_size):
        for col in range(grid_size):

            x1 = int(col * width / grid_size)
            y1 = int(row * height / grid_size)
            x2 = int((col + 1) * width / grid_size)
            y2 = int((row + 1) * height / grid_size)

            # Save original region pixels.
            original_region = image_array[y1:y2, x1:x2].copy()

            try:
                # Temporarily mask the selected region.
                image_array[y1:y2, x1:x2] = 127

                masked_image = Image.fromarray(image_array)

                # Detector accepts an image path, so use an in-memory
                # file object instead of a temporary disk file.
                import io

                buffer = io.BytesIO()
                masked_image.save(buffer, format="PNG")
                buffer.seek(0)

                # Save a temporary file only because detect_image()
                # currently expects a file path.
                import tempfile

                temp_path = None

                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".png",
                        delete=False
                    ) as temp_file:
                        temp_path = temp_file.name
                        temp_file.write(buffer.getvalue())

                    masked_result = detect_image(temp_path)

                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

                masked_score = masked_result["ai_generated_score"]

                influence = abs(baseline_score - masked_score)
                influence_values.append(influence)

                regions.append({
                    "region": f"R{row + 1}C{col + 1}",
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "influence_score": round(influence, 4)
                })

            finally:
                # Restore the original pixels.
                image_array[y1:y2, x1:x2] = original_region

                del original_region

    maximum = max(influence_values, default=0)

    for region in regions:
        if maximum > 0:
            region["normalized_influence"] = round(
                region["influence_score"] / maximum * 100,
                2
            )
        else:
            region["normalized_influence"] = 0.0

    del image_array

    return {
        "method": f"{grid_size}x{grid_size} Occlusion Sensitivity",
        "grid_size": grid_size,
        "regions_analyzed": len(regions),
        "regions": regions,
        "explanation": (
            "Higher influence indicates that masking the region "
            "changed the detector output more. This does not prove "
            "that the region is manipulated."
        )
    }
