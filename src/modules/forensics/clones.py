"""
Zones of a picture copied from another place of it. Not called: see analyze_forensics.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Clone detection parameters
CLONE_BLOCK_SIZE = 16  # Size of blocks to compare (pixels)
CLONE_MIN_VARIANCE = 15.0  # Ignore blocks with std < this (uniform/low-detail regions)
CLONE_HASH_BINS = 8  # Number of brightness bins for perceptual hash
CLONE_MIN_DISTANCE = 64  # Minimum pixel distance between clones (ignore neighbors)
CLONE_MIN_GROUP_SIZE = 10  # Minimum matching blocks to flag (higher = fewer false positives)
CLONE_MAX_IMAGE_PIXELS = 2_000_000  # Skip images larger than this (performance limit)


def compute_block_hash(block: np.ndarray, bins: int = CLONE_HASH_BINS) -> tuple:
    """
    Compute a perceptual hash for an image block.

    Instead of exact pixel matching (which fails with slight compression
    differences), we compute a "fuzzy" hash based on average brightness
    in sub-regions of the block.

    Args:
        block: A small grayscale image block (e.g., 16x16 pixels)
        bins: Number of sub-regions per axis. 8 bins on a 16x16 block
              means each sub-region is 2x2 pixels.

    Returns:
        Tuple of ints representing the brightness levels (hashable)
    """
    h, w = block.shape
    bin_h = h // bins
    bin_w = w // bins

    # Average brightness of each sub-region, quantized to reduce noise
    values = []
    for by in range(bins):
        for bx in range(bins):
            sub = block[by * bin_h:(by + 1) * bin_h, bx * bin_w:(bx + 1) * bin_w]
            # Quantize to 16 levels (0-255 → 0-15) for fuzzy matching
            values.append(int(np.mean(sub)) // 16)

    return tuple(values)


def detect_clones(
    image: np.ndarray,
    block_size: int = CLONE_BLOCK_SIZE,
    min_variance: float = CLONE_MIN_VARIANCE,
    min_distance: int = CLONE_MIN_DISTANCE,
    min_group_size: int = CLONE_MIN_GROUP_SIZE,
) -> list[dict]:
    """
    Detect copy-pasted regions within an image.

    Splits the image into blocks, hashes each one, and finds blocks
    that appear in multiple non-adjacent locations.

    Uses a two-level approach:
    1. Perceptual hash for fast candidate matching
    2. Exact pixel comparison to confirm matches (reduces false positives)

    Args:
        image: The image to analyze (BGR, numpy array)
        block_size: Size of blocks to compare
        min_variance: Ignore blocks with lower variance (uniform regions)
        min_distance: Minimum pixel distance between matches
        min_group_size: Minimum matching blocks to consider as clone

    Returns:
        List of clone groups. Each group is a dict with:
        - positions: list of (x, y) where this pattern appears
        - count: number of copies found
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Skip images that are too large (performance safeguard)
    if h * w > CLONE_MAX_IMAGE_PIXELS:
        logger.info(f"Image too large for clone detection ({w}x{h}), skipping")
        return []

    # Step 1: compute perceptual hash for each non-uniform block
    from collections import defaultdict
    hash_map = defaultdict(list)

    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            block = gray[y:y + block_size, x:x + block_size]

            # Skip uniform blocks (white background, solid colors, gradients)
            if np.std(block) < min_variance:
                continue

            block_hash = compute_block_hash(block)
            hash_map[block_hash].append((x, y, block))

    # Step 2: for each hash group, verify with exact pixel comparison
    clone_groups = []
    for block_hash, entries in hash_map.items():
        if len(entries) < 2:
            continue

        # Verify candidates: only keep pairs where pixels actually match closely
        # This filters out blocks that hash the same but look different
        verified = []
        for i, (x1, y1, b1) in enumerate(entries):
            for j, (x2, y2, b2) in enumerate(entries):
                if j <= i:
                    continue
                dist = abs(x1 - x2) + abs(y1 - y2)
                if dist < min_distance:
                    continue
                # Compare actual pixels — mean absolute difference must be low
                mad = np.mean(np.abs(b1.astype(int) - b2.astype(int)))
                if mad < 3:  # Very similar (within 3 brightness levels)
                    if (x1, y1) not in verified:
                        verified.append((x1, y1))
                    if (x2, y2) not in verified:
                        verified.append((x2, y2))

        if len(verified) >= min_group_size:
            # Filter out table/grid patterns: if all positions share
            # the same Y (horizontal line) or same X (vertical line),
            # it's repetitive structure, not a copy-paste
            xs = set(p[0] for p in verified)
            ys = set(p[1] for p in verified)
            if len(ys) <= 2 or len(xs) <= 2:
                # All blocks on 1-2 rows or 1-2 columns = table pattern
                continue

            clone_groups.append({
                "positions": verified,
                "count": len(verified),
            })

    return clone_groups


def analyze_clones(image: np.ndarray) -> dict:
    """
    Run full clone detection analysis on a single image.

    Args:
        image: The original image (BGR, numpy array)

    Returns:
        Dict with keys: clone_groups, total_clones, is_suspicious
    """
    clone_groups = detect_clones(image)
    total_clones = sum(g["count"] for g in clone_groups)
    return {
        "clone_groups": clone_groups,
        "total_clones": total_clones,
        "is_suspicious": total_clones > 0,
    }
