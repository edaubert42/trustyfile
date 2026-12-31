"""
Error Level Analysis: the zones of a picture that were not compressed like the rest.
"""

import cv2
import numpy as np

# ELA parameters
ELA_JPEG_QUALITY = 95  # Quality level for re-compression
ELA_SCALE = 20  # Amplification factor for differences
ELA_THRESHOLD_SIGMAS = 3.0  # Number of standard deviations above mean = suspicious
ELA_MIN_REGION_AREA = 500  # Minimum suspicious region size in pixels
ELA_SUSPICIOUS_RATIO = 0.03  # 3% of image area = suspicious


def compute_ela(image: np.ndarray, quality: int = ELA_JPEG_QUALITY, scale: int = ELA_SCALE) -> np.ndarray:
    """
    Compute Error Level Analysis on an image.

    Re-saves the image as JPEG at a known quality, then computes the
    amplified difference between the original and re-saved version.
    Edited regions show higher differences because they've been compressed
    fewer times than the rest of the image.

    Args:
        image: The original image as a numpy array (BGR format, from OpenCV)
        quality: JPEG quality for re-compression (0-100). Higher = less compression.
        scale: Amplification factor for the difference. Higher = more visible.

    Returns:
        The amplified difference image (same size as input)

    Raises:
        ValueError: If the image cannot be encoded as JPEG
    """
    # Step 1: re-save as JPEG in memory (not on disk)
    success, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise ValueError("Failed to encode image as JPEG")

    # Step 2: reload from the JPEG buffer
    recompressed = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    # Step 3: pixel-by-pixel absolute difference
    diff = cv2.absdiff(image, recompressed)

    # Step 4: amplify to make differences visible
    amplified = cv2.multiply(diff, scale)

    return amplified


def detect_suspicious_regions(
    ela_image: np.ndarray,
    n: float = ELA_THRESHOLD_SIGMAS,
    min_area: int = ELA_MIN_REGION_AREA,
) -> list[dict]:
    """
    Find regions in an ELA image that are abnormally bright (= potentially edited).

    Uses mean + n*std as a dynamic threshold. Pixels above this threshold
    are considered suspicious. We then find contours around those pixels
    and filter out tiny regions (noise).

    Args:
        ela_image: The ELA difference image (from compute_ela)
        n: Number of standard deviations above mean for the threshold.
           Higher = fewer false positives but might miss subtle edits.
        min_area: Minimum contour area in pixels to consider (filters noise)

    Returns:
        List of dicts with keys: x, y, w, h, area (bounding rectangles)
    """
    # Convert to grayscale (one value per pixel instead of 3)
    gray = cv2.cvtColor(ela_image, cv2.COLOR_BGR2GRAY)

    # Dynamic threshold based on image statistics
    mean = np.mean(gray)
    std = np.std(gray)
    threshold = mean + (n * std)

    # Create binary mask: white = above threshold, black = below
    _, binary_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Find contours of suspicious regions
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter out small contours (noise) and extract bounding rectangles
    suspicious = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(contour)
            suspicious.append({"x": x, "y": y, "w": w, "h": h, "area": area})

    return suspicious


# --- Grid / repetitive-texture guard for ELA ------------------------------
# ELA lights up on repetitive high-frequency texture — table cell borders and 2D
# barcodes (QR / Datamatrix / the French 2D-Doc) — exactly as it does on a real
# edit. A genuine splice is a FEW irregular regions; a table/barcode is MANY
# near-uniform tiles on a regular lattice. We suppress the latter so legitimate
# invoices with a barcode or a bordered table don't read as "major edit".
ELA_GRID_MIN_ZONES = 6      # a real edit is a handful of regions, not dozens
ELA_GRID_SIZE_CV_MAX = 0.35 # zone dimensions this uniform = machine-drawn tiles
ELA_GRID_MIN_ROWS = 3
ELA_GRID_MIN_COLS = 3


def _cv(values: list[float]) -> float:
    """Coefficient of variation (std / mean). 0 = perfectly uniform."""
    if not values:
        return 1.0
    m = float(np.mean(values))
    return float(np.std(values)) / m if m > 0 else 1.0


def _count_clusters(sorted_vals: list[float], tol: float) -> int:
    """Number of clusters in sorted values, splitting where the gap exceeds tol."""
    if not sorted_vals:
        return 0
    clusters = 1
    for prev, cur in zip(sorted_vals, sorted_vals[1:]):
        if cur - prev > tol:
            clusters += 1
    return clusters


def _zones_form_regular_grid(zones: list[dict]) -> bool:
    """True if the suspicious zones look like a table/barcode lattice, not an edit.

    Requires all three: enough zones (dozens, not a few), near-uniform tile size,
    and a genuine 2-D lattice (>=3 rows AND >=3 columns of aligned centres). A
    single region, a couple of irregular blobs, or a single row/column all fail.
    """
    if len(zones) < ELA_GRID_MIN_ZONES:
        return False
    widths = [z["w"] for z in zones]
    heights = [z["h"] for z in zones]
    if _cv(widths) > ELA_GRID_SIZE_CV_MAX or _cv(heights) > ELA_GRID_SIZE_CV_MAX:
        return False
    col_tol = float(np.median(widths)) * 0.5
    row_tol = float(np.median(heights)) * 0.5
    ncols = _count_clusters(sorted(z["x"] + z["w"] / 2 for z in zones), col_tol)
    nrows = _count_clusters(sorted(z["y"] + z["h"] / 2 for z in zones), row_tol)
    return ncols >= ELA_GRID_MIN_COLS and nrows >= ELA_GRID_MIN_ROWS


def analyze_ela(image: np.ndarray, n: float = ELA_THRESHOLD_SIGMAS) -> dict:
    """
    Run full ELA analysis on a single image.

    Combines compute_ela + detect_suspicious_regions and returns
    a summary with zones found, total suspicious area, and a ratio.

    Args:
        image: The original image (BGR, numpy array)
        n: Threshold sensitivity (standard deviations)

    Returns:
        Dict with keys: zones, total_suspicious_area, suspicious_ratio,
        is_grid, is_suspicious
    """
    ela_image = compute_ela(image)
    zones = detect_suspicious_regions(ela_image, n)
    total_area = sum(zone["area"] for zone in zones)
    height, width = image.shape[:2]
    ratio = total_area / (height * width)
    # Residual: is_grid is computed over the UNION of zones, so a splice sharing
    # the same extracted image as a large barcode/table lattice could hide among
    # its tiles (2 outliers don't lift the CV). Low risk — ELA runs per-image and
    # the overlay/metadata/revision signals are independent — but ELA is not
    # authoritative on barcoded pages; treat it as one signal among several.
    is_grid = _zones_form_regular_grid(zones)
    return {
        "zones": zones,
        "total_suspicious_area": total_area,
        "suspicious_ratio": ratio,
        "is_grid": is_grid,
        # repetitive texture (barcode/table) is NOT an edit, even above threshold
        "is_suspicious": (ratio > ELA_SUSPICIOUS_RATIO) and not is_grid,
    }
