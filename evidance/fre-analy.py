import cv2
import numpy as np


def analyze_frequency(image_path, grid_size=4):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape
    regions = []
    frequency_values = []

    for row in range(grid_size):
        for col in range(grid_size):

            x1 = int(col * width / grid_size)
            y1 = int(row * height / grid_size)
            x2 = int((col + 1) * width / grid_size)
            y2 = int((row + 1) * height / grid_size)

            patch = gray[y1:y2, x1:x2]

            if patch.size == 0:
                continue

            patch_float = np.float32(patch)

            # Calculate 2D Fourier Transform
            fft = np.fft.fft2(patch_float)
            fft_shift = np.fft.fftshift(fft)

            magnitude = np.abs(fft_shift)

            # Calculate average frequency magnitude
            frequency_strength = float(
                np.mean(np.log1p(magnitude))
            )

            frequency_values.append(frequency_strength)

            regions.append({
                "region": f"R{row + 1}C{col + 1}",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "frequency_strength": round(
                    frequency_strength, 4
                )
            })

    mean_frequency = float(np.mean(frequency_values))
    std_frequency = float(np.std(frequency_values))

    for region in regions:

        difference = abs(
            region["frequency_strength"] - mean_frequency
        )

        if std_frequency > 0:
            anomaly_score = min(
                (difference / std_frequency) * 25,
                100
            )
        else:
            anomaly_score = 0

        region["anomaly_score"] = round(
            anomaly_score, 2
        )

    return {
        "method": "2D FFT Frequency Variation Analysis",
        "regions_analyzed": len(regions),
        "regions": regions,
        "explanation": (
            "Higher scores indicate frequency variation "
            "relative to other regions. This does not prove "
            "image manipulation."
        )
    }
