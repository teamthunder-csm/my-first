import cv2
import numpy as np


def analyze_manipulation(image_path, grid_size=4):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape

    # Estimate local noise using a high-pass residual
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    noise_map = cv2.absdiff(gray, blurred)

    # Calculate local edge information
    edge_map = cv2.Canny(gray, 100, 200)

    regions = []

    for row in range(grid_size):
        for col in range(grid_size):

            x1 = int(col * width / grid_size)
            y1 = int(row * height / grid_size)
            x2 = int((col + 1) * width / grid_size)
            y2 = int((row + 1) * height / grid_size)

            noise_patch = noise_map[y1:y2, x1:x2]
            edge_patch = edge_map[y1:y2, x1:x2]

            if noise_patch.size == 0:
                continue

            noise_strength = float(
                np.mean(noise_patch)
            )

            edge_density = float(
                np.mean(edge_patch > 0)
            )

            regions.append({
                "region": f"R{row + 1}C{col + 1}",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "noise_strength": round(
                    noise_strength, 4
                ),
                "edge_density": round(
                    edge_density, 4
                )
            })

    # Compare measurements across regions
    noise_values = np.array([
        r["noise_strength"] for r in regions
    ])

    edge_values = np.array([
        r["edge_density"] for r in regions
    ])

    noise_mean = float(np.mean(noise_values))
    noise_std = float(np.std(noise_values))

    edge_mean = float(np.mean(edge_values))
    edge_std = float(np.std(edge_values))

    for region in regions:

        noise_difference = abs(
            region["noise_strength"] - noise_mean
        )

        edge_difference = abs(
            region["edge_density"] - edge_mean
        )

        if noise_std > 0:
            noise_score = min(
                noise_difference / noise_std * 25,
                100
            )
        else:
            noise_score = 0

        if edge_std > 0:
            edge_score = min(
                edge_difference / edge_std * 25,
                100
            )
        else:
            edge_score = 0

        region["noise_anomaly_score"] = round(
            noise_score, 2
        )

        region["edge_anomaly_score"] = round(
            edge_score, 2
        )

        region["manipulation_indicator"] = round(
            (noise_score + edge_score) / 2,
            2
        )

    return {
        "method": "Local Noise and Edge Consistency Analysis",
        "regions_analyzed": len(regions),
        "regions": regions,
        "explanation": (
            "Higher scores indicate local noise or edge "
            "variation relative to the image. These are "
            "investigation indicators, not proof of editing."
        )
    }
