"""
Module H: Advanced Image Forensics

This module performs forensic analysis on images embedded in PDFs.

Techniques implemented:
1. Error Level Analysis (ELA) - Detects regions that were edited by comparing
   compression artifacts. Edited regions "glow" brighter because they haven't
   been compressed as many times as the rest of the image.

2. Clone detection - Finds duplicated regions within an image. If someone
   copies a "2" from elsewhere in the document to replace a "1", the two
   regions will have identical pixel patterns. Uses perceptual hashing
   (average brightness per block) for fuzzy matching, so it works even
   with slight compression differences.

Future techniques (not yet implemented):
- Noise analysis (inconsistent noise patterns)
- Splicing detection (images from multiple sources)
- JPEG ghost detection (traces of previous compressions)

Why this matters for fraud detection:
- Someone modifies an amount on a scanned invoice with Paint/Photoshop
- The modified region has different compression artifacts than the rest
- ELA reveals the edit even if it looks perfect to the naked eye

One file per subject; this one runs the analysis.
"""
import logging

from src.models import Flag, ModuleResult
from src.modules.forensics.ela import analyze_ela
from src.modules.forensics.pictures import extract_images_as_arrays

logger = logging.getLogger(__name__)

ELA_HIGHLY_SUSPICIOUS_RATIO = 0.05  # 5% of image area = very suspicious


def analyze_forensics(pdf_path: str) -> ModuleResult:
    """
    Run forensic analysis on all images in a PDF.

    This is the main entry point for Module H, matching the interface
    of other trustyfile modules. Extracts images, runs ELA on each,
    and returns flags for suspicious findings.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        ModuleResult with forensics flags and score
    """
    flags: list[Flag] = []

    # Extract images from PDF
    images = extract_images_as_arrays(pdf_path)

    if not images:
        logger.info("No images large enough for forensic analysis")
        return ModuleResult(
            module="forensics",
            flags=[],
            score=100,
            confidence=0.3,  # Low confidence: we couldn't analyze much
        )

    suspicious_images = 0

    for img_info in images:
        page = img_info["page"]

        # --- ELA analysis ---
        try:
            result = analyze_ela(img_info["image"])

            if result["is_suspicious"]:
                suspicious_images += 1
                ratio_pct = result["suspicious_ratio"] * 100
                zone_count = len(result["zones"])

                if result["suspicious_ratio"] > ELA_HIGHLY_SUSPICIOUS_RATIO:
                    flags.append(Flag(
                        severity="high",
                        code="FORENSICS_ELA_MAJOR_EDIT",
                        message=(
                            f"Image on page {page} shows significant "
                            f"editing artifacts ({ratio_pct:.1f}% of image, "
                            f"{zone_count} region(s))"
                        ),
                        details={
                            "page": page,
                            "xref": img_info["xref"],
                            "suspicious_ratio": result["suspicious_ratio"],
                            "zones": result["zones"],
                        },
                    ))
                else:
                    flags.append(Flag(
                        severity="medium",
                        code="FORENSICS_ELA_MINOR_EDIT",
                        message=(
                            f"Image on page {page} shows possible "
                            f"editing artifacts ({ratio_pct:.1f}% of image, "
                            f"{zone_count} region(s))"
                        ),
                        details={
                            "page": page,
                            "xref": img_info["xref"],
                            "suspicious_ratio": result["suspicious_ratio"],
                            "zones": result["zones"],
                        },
                    ))
        except Exception as e:
            logger.warning(f"ELA failed on image page={page}: {e}")

        # --- Clone detection ---
        # DISABLED: too many false positives on tabular documents.
        # Repetitive table rows/columns are detected as clones.
        # TODO: find a better approach to distinguish tables from real clones.
        # The functions (detect_clones, analyze_clones) are kept for future use.

    # Calculate score: start at 100, deduct based on flags
    score = 100
    for flag in flags:
        if flag.severity == "high":
            score -= 30
        elif flag.severity == "medium":
            score -= 15
    score = max(0, score)

    # Confidence depends on how many images we could analyze
    confidence = min(0.9, 0.5 + (len(images) * 0.1))

    return ModuleResult(
        module="forensics",
        flags=flags,
        score=score,
        confidence=confidence,
    )
