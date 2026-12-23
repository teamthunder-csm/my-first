import base64
import os
import cv2
import tempfile

from backend.image.detector import detect_image
from backend.image.localizer import generate_image_evidence


def analyze_video(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError("Video file not found")

    video = cv2.VideoCapture(file_path)

    if not video.isOpened():
        raise ValueError("Unable to open video file")

    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

        duration = total_frames / fps if fps > 0 else 0

        if total_frames <= 0:
            raise ValueError("Video contains no readable frames")

        # Step 1: Select three frames
        fractions = [0, 0.50, 0.90]

        sample_positions = sorted(set(
            min(total_frames - 1, int(total_frames * fraction))
            for fraction in fractions
        ))

        frame_results = []

        with tempfile.TemporaryDirectory() as temp_dir:

            # Step 2: Analyze sampled frames
            for index, position in enumerate(sample_positions):

                video.set(cv2.CAP_PROP_POS_FRAMES, position)

                success, frame = video.read()

                if not success:
                    continue

                frame_path = os.path.join(
                    temp_dir,
                    f"frame_{index}.jpg"
                )

                if not cv2.imwrite(frame_path, frame):
                    continue

                try:
                    detection = detect_image(frame_path)

                    score = detection.get("ai_generated_score")

                    if score is None:
                        score = (
                            float(detection["score_percentage"]) / 100
                        )

                    score = max(0.0, min(1.0, float(score)))

                    frame_results.append({
                        "frame_number": position,
                        "timestamp_seconds": round(
                            position / fps, 2
                        ) if fps > 0 else 0,
                        "width": int(frame.shape[1]),
                        "height": int(frame.shape[0]),
                        "ai_detection": detection,
                        "ai_generated_score": score,
                        "score_percentage": round(score * 100, 2),
                        "analysis_status": "success"
                    })

                except Exception as error:
                    frame_results.append({
                        "frame_number": position,
                        "timestamp_seconds": round(
                            position / fps, 2
                        ) if fps > 0 else 0,
                        "analysis_status": "failed",
                        "error": str(error)
                    })

            # Step 3: Collect successful detections
            successful_frames = [
                frame for frame in frame_results
                if frame["analysis_status"] == "success"
            ]

            if not successful_frames:
                raise RuntimeError(
                    "No video frames could be analyzed successfully"
                )

            # Step 4: Calculate average score
            scores = [
                frame["ai_generated_score"]
                for frame in successful_frames
            ]

            average_score = sum(scores) / len(scores)

            highest_frame = max(
                successful_frames,
                key=lambda frame: frame["ai_generated_score"]
            )

            # Step 5: Localize the highest-scoring frame
            localization_result = None
            selected_frame_image = None
            localization_status = "failed"

            try:
                video.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    highest_frame["frame_number"]
                )

                success, target_frame = video.read()

                if not success:
                    raise RuntimeError(
                        "Unable to reload the selected frame"
                    )

                # Prepare selected frame for frontend visualization
                preview_frame = target_frame.copy()

                preview_height, preview_width = preview_frame.shape[:2]

                scale = min(
                    1.0,
                    1000 / max(preview_width, preview_height)
                )

                if scale < 1.0:
                    preview_frame = cv2.resize(
                        preview_frame,
                        (
                            int(preview_width * scale),
                            int(preview_height * scale)
                        )
                    )

                encoded_success, encoded_image = cv2.imencode(
                    ".jpg",
                    preview_frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                )

                if encoded_success:
                    selected_frame_image = (
                        "data:image/jpeg;base64,"
                        + base64.b64encode(encoded_image).decode("utf-8")
                    )

                target_path = os.path.join(
                    temp_dir,
                    "localization_frame.jpg"
                )

                if not cv2.imwrite(target_path, target_frame):
                    raise RuntimeError(
                        "Unable to save frame for localization"
                    )

                localization_result = generate_image_evidence(
                    target_path,
                    highest_frame["ai_generated_score"],
                    grid_size=2
                )

                localization_status = "success"

            except Exception as error:
                localization_result = {
                    "message": "Frame localization could not be completed.",
                    "error": str(error)
                }

            # Step 6: Interpret average score
            interpretation = (
                "Higher AI-generated likelihood"
                if average_score >= 0.5
                else "Lower AI-generated likelihood"
            )

        return {
            "processing_status": "success",
            "detection_status": "success",
            "localization_status": localization_status,

            "video_information": {
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "total_frames": total_frames,
                "duration_seconds": round(duration, 2)
            },

            "ai_detection": {
                "model": "CommunityForensics-DeepfakeDet-ViT-INT8",
                "ai_generated_score": round(average_score, 4),
                "score_percentage": round(
                    average_score * 100, 2
                ),
                "interpretation": interpretation,
                "aggregation_method": (
                    "Average of successfully analyzed sampled frames"
                ),
                "warning": (
                    "This is a model estimate based on sampled frames, "
                    "not definitive proof of video manipulation or authenticity."
                )
            },

            "frame_analysis": frame_results,

            "frames_analyzed": len(successful_frames),

            "highest_scoring_frame": {
                "frame_number": highest_frame["frame_number"],
                "timestamp_seconds": highest_frame["timestamp_seconds"],
                "score_percentage": highest_frame["score_percentage"]
            },

            "selected_frame_image": selected_frame_image,

            "evidence_localization": localization_result,

            "message": (
                "Video frame detection and evidence localization completed."
            )
        }

    finally:
        video.release()
