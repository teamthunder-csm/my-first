def fuse_region_evidence(
    texture_result,
    frequency_result,
    manipulation_result,
    occlusion_result=None
):
    """
    Combine regional evidence from multiple analyzers.

    This is a preliminary heuristic ranking system,
    not a calibrated probability of manipulation.
    """

    texture_regions = texture_result.get("regions", [])
    frequency_regions = frequency_result.get("regions", [])
    manipulation_regions = manipulation_result.get("regions", [])

    if not texture_regions:
        raise ValueError("Texture evidence is missing.")

    if not frequency_regions:
        raise ValueError("Frequency evidence is missing.")

    if not manipulation_regions:
        raise ValueError("Manipulation evidence is missing.")

    # Index evidence by region ID
    texture_map = {
        r["region"]: r for r in texture_regions
    }

    frequency_map = {
        r["region"]: r for r in frequency_regions
    }

    manipulation_map = {
        r["region"]: r for r in manipulation_regions
    }

    occlusion_regions = (
        occlusion_result.get("regions", [])
        if occlusion_result else []
    )

    fused_regions = []

    for region_id, texture in texture_map.items():

        if region_id not in frequency_map:
            continue

        if region_id not in manipulation_map:
            continue

        frequency = frequency_map[region_id]
        manipulation = manipulation_map[region_id]

        texture_score = float(
            texture.get("anomaly_score", 0)
        )

        frequency_score = float(
            frequency.get("anomaly_score", 0)
        )

        manipulation_score = float(
            manipulation.get("manipulation_indicator", 0)
        )

        # Find the coarse occlusion region containing
        # the center of this finer region.
        center_x = (
            texture["x1"] + texture["x2"]
        ) / 2

        center_y = (
            texture["y1"] + texture["y2"]
        ) / 2

        occlusion_score = None

        for occ in occlusion_regions:

            if (
                occ["x1"] <= center_x < occ["x2"]
                and occ["y1"] <= center_y < occ["y2"]
            ):
                occlusion_score = float(
                    occ.get("normalized_influence", 0)
                )
                break

        signals = [
            texture_score,
            frequency_score,
            manipulation_score
        ]

        weights = [0.30, 0.30, 0.40]

        if occlusion_score is not None:
            signals.append(occlusion_score)
            weights.append(0.20)

            # Reduce other weights proportionally
            weights = [
                w * 0.80 for w in weights[:3]
            ] + [0.20]

        total_weight = sum(weights)

        evidence_score = sum(
            score * weight
            for score, weight in zip(signals, weights)
        ) / total_weight

        # Count independently elevated signals
        supporting_signals = []

        if texture_score >= 50:
            supporting_signals.append("texture")

        if frequency_score >= 50:
            supporting_signals.append("frequency")

        if manipulation_score >= 50:
            supporting_signals.append("manipulation")

        if (
            occlusion_score is not None
            and occlusion_score >= 50
        ):
            supporting_signals.append("occlusion")

        fused_regions.append({
            "region": region_id,
            "x1": texture["x1"],
            "y1": texture["y1"],
            "x2": texture["x2"],
            "y2": texture["y2"],
            "evidence_score": round(evidence_score, 2),
            "supporting_signals": supporting_signals,
            "support_count": len(supporting_signals),
            "texture_score": round(texture_score, 2),
            "frequency_score": round(frequency_score, 2),
            "manipulation_score": round(manipulation_score, 2),
            "occlusion_influence": (
                round(occlusion_score, 2)
                if occlusion_score is not None
                else None
            )
        })

    # Highest evidence score first
    fused_regions.sort(
        key=lambda r: r["evidence_score"],
        reverse=True
    )

    for region in fused_regions:

        if (
            region["evidence_score"] >= 60
            and region["support_count"] >= 2
        ):
            region["status"] = "review_candidate"

        elif region["evidence_score"] >= 40:
            region["status"] = "weak_indicator"

        else:
            region["status"] = "no_strong_indicator"

    return {
        "method": "Multi-Signal Region Evidence Fusion",
        "regions_analyzed": len(fused_regions),
        "regions": fused_regions,
        "explanation": (
            "Regions are ranked using texture, frequency, "
            "manipulation and optional occlusion evidence. "
            "These scores are heuristic indicators, not "
            "probabilities or proof of manipulation."
        )
    }
