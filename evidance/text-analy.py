import cv2
import numpy as np


def analyze_texture(image_path, grid_size=4):
    """
    Analyze local texture variations across an image.

    Returns region-level texture anomaly measurements.
    These measurements are indicators, not proof of manipulation.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape
    regions = []
    texture_values = []

    for row in range(grid_size):
        for col in range(grid_size):

            x1 = int(col * width / grid_size)
            y1 = int(row * height / grid_size)
            x2 = int((col + 1) * width / grid_size)
            y2 = int((row + 1) * height / grid_size)

            patch = gray[y1:y2, x1:x2]

            if patch.size == 0:
                continue

            # Measure local texture using Laplacian variance
            texture_strength = float(
                cv2.Laplacian(
                    patch,
                    cv2.CV_64F
                ).var()
            )

            texture_values.append(texture_strength)

            regions.append({
                "region": f"R{row + 1}C{col + 1}",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "texture_strength": round(texture_strength, 4)
            })

    # Calculate the overall texture distribution
    mean_texture = float(np.mean(texture_values))
    std_texture = float(np.std(texture_values))

    for region in regions:

        difference = abs(
            region["texture_strength"] - mean_texture
        )

        if std_texture > 0:
            anomaly_score = min(
                (difference / std_texture) * 25,
                100
            )
        else:
            anomaly_score = 0

        region["anomaly_score"] = round(
            anomaly_score, 2
        )

    return {
        "method": "Laplacian Texture Variation Analysis",
        "regions_analyzed": len(regions),
        "regions": regions,
        "explanation": (
            "Higher scores indicate texture variation "
            "relative to other regions. This is not proof "
            "of image manipulation."
        )
    }
