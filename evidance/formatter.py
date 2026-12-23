def format_evidence_report(
    detection_result,
    fusion_result,
    texture_result=None,
    frequency_result=None,
    manipulation_result=None
):
    """
    Convert image analysis results into a common ELS report.

    Regional evidence scores are heuristic indicators,
    not probabilities of manipulation.
    """

    if not isinstance(detection_result, dict):
        raise ValueError("Invalid detection result.")

    if not isinstance(fusion_result, dict):
        raise ValueError("Invalid fusion result.")

    regions = fusion_result.get("regions", [])

    formatted_regions = []

    for region in regions:

        signals = region.get("supporting_signals", [])

        evidence_names = {
            "texture": "Unusual texture variation",
            "frequency": "Unusual frequency variation",
            "manipulation": "Local noise or edge variation",
            "occlusion": "Detector output sensitivity"
        }

        explanations = [
            evidence_names[name]
            for name in signals
            if name in evidence_names
        ]

        status = region.get("status", "unreviewed")

        if status == "review_candidate":
            summary = (
                "Multiple evidence signals support "
                "further investigation of this region."
            )
        elif status == "weak_indicator":
            summary = (
                "Some regional variation was identified, "
                "but supporting evidence is limited."
            )
        else:
            summary = (
                "No strong regional indicators were "
                "identified by the current analyzers."
            )

        formatted_regions.append({
            "region": region["region"],
            "coordinates": {
                "x1": region["x1"],
                "y1": region["y1"],
                "x2": region["x2"],
                "y2": region["y2"]
            },
            "evidence_score": region["evidence_score"],
            "status": status,
            "support_count": region["support_count"],
            "supporting_signals": signals,
            "evidence_explanations": explanations,
            "measurements": {
                "texture": region.get("texture_score"),
                "frequency": region.get("frequency_score"),
                "manipulation": region.get("manipulation_score"),
                "occlusion": region.get("occlusion_influence")
            },
            "summary": summary
        })

    # Separate image-level detection from regional evidence
    image_score = detection_result.get("score_percentage")

    report = {
        "system": "ELS - Evidence Localization System",
        "processing_status": "success",

        "image_assessment": {
            "model": detection_result.get("model"),
            "ai_generated_score": image_score,
            "interpretation": detection_result.get(
                "interpretation",
                "Unavailable"
            ),
            "warning": detection_result.get(
                "warning",
                "This is an automated model estimate."
            )
        },

        "regional_evidence": {
            "method": fusion_result.get("method"),
            "regions_analyzed": len(formatted_regions),
            "review_candidates": sum(
                1 for r in formatted_regions
                if r["status"] == "review_candidate"
            ),
            "regions": formatted_regions
        },

        "analyzer_status": {
            "texture": "completed" if texture_result is not None else "unavailable",
            "frequency": "completed" if frequency_result is not None else "unavailable",
            "manipulation": "completed" if manipulation_result is not None else "unavailable"
        },

        "limitations": [
            "Regional anomaly indicators do not prove manipulation.",
            "Natural image content and compression can create anomalies.",
            "The AI-generated score is an image-level estimate, not a regional score.",
            "The regional evidence score is not a calibrated probability."
        ]
    }

    return report
