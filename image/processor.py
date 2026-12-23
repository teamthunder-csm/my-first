import os

from PIL import Image, ImageStat, ImageOps

from backend.image.detector import detect_image
from backend.image.localizer import generate_image_evidence

from backend.evidence.texture_analyzer import analyze_texture
from backend.evidence.frequency_analyzer import analyze_frequency
from backend.evidence.manipulation_analyzer import analyze_manipulation
from backend.evidence.region_fusion import fuse_region_evidence
from backend.evidence.evidence_formatter import format_evidence_report


def analyze_image(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError("Image file not found")

    # Step 1: Validate image
    with Image.open(file_path) as img:
        img.verify()

    # Step 2: Extract image information
    with Image.open(file_path) as img:
        image_format = img.format
        original_mode = img.mode

        img = ImageOps.exif_transpose(img)

        width, height = img.size

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions")

        rgb_image = img.convert("RGB")
        statistics = ImageStat.Stat(rgb_image)

        channel_means = statistics.mean

        image_information = {
            "width": width,
            "height": height,
            "format": image_format,
            "color_mode": original_mode,
            "aspect_ratio": round(width / height, 2),
            "file_size_bytes": os.path.getsize(file_path)
        }

        visual_features = {
            "average_red": round(channel_means[0], 2),
            "average_green": round(channel_means[1], 2),
            "average_blue": round(channel_means[2], 2)
        }

    # Step 3: Existing AI image detector
    detection_result = detect_image(file_path)

    # Step 4: Existing occlusion localization
    localization_result = None
    localization_status = "failed"

    try:
        baseline_score = detection_result["ai_generated_score"]

        localization_result = generate_image_evidence(
            file_path,
            baseline_score,
            grid_size=2
        )

        localization_status = "success"

    except Exception as error:
        localization_result = {
            "message": "Occlusion localization could not be completed.",
            "error": str(error)
        }

    # Step 5: Run specialized evidence analyzers
    texture_result = None
    frequency_result = None
    manipulation_result = None

    analyzer_errors = {}

    try:
        texture_result = analyze_texture(file_path)
    except Exception as error:
        analyzer_errors["texture"] = str(error)

    try:
        frequency_result = analyze_frequency(file_path)
    except Exception as error:
        analyzer_errors["frequency"] = str(error)

    try:
        manipulation_result = analyze_manipulation(file_path)
    except Exception as error:
        analyzer_errors["manipulation"] = str(error)

    # Step 6: Combine regional evidence
    fusion_result = None
    evidence_report = None
    evidence_analysis_status = "failed"

    if all([
        texture_result,
        frequency_result,
        manipulation_result
    ]):

        try:
            fusion_result = fuse_region_evidence(
                texture_result,
                frequency_result,
                manipulation_result,
                occlusion_result=localization_result
            )

            # Step 7: Format the common evidence report
            evidence_report = format_evidence_report(
                detection_result,
                fusion_result,
                texture_result,
                frequency_result,
                manipulation_result
            )

            evidence_analysis_status = "success"

        except Exception as error:
            analyzer_errors["fusion_or_formatter"] = str(error)

    # Step 8: Return combined results
    return {
        "processing_status": "success",
        "detection_status": "success",

        "localization_status": localization_status,
        "evidence_analysis_status": evidence_analysis_status,

        "image_information": image_information,
        "visual_features": visual_features,

        "ai_detection": detection_result,

        "evidence_localization": localization_result,

        "specialized_evidence": {
            "texture": texture_result,
            "frequency": frequency_result,
            "manipulation": manipulation_result
        },

        "region_fusion": fusion_result,
        "evidence_report": evidence_report,

        "evidence_analyzer_errors": analyzer_errors,

        "message": "Image detection and evidence analysis completed."
    }
