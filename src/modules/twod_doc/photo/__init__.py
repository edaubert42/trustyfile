"""
2D-Doc from a phone photo.

A landlord holds a paper tax notice, energy bill or ID card and photographs the
2D-Doc barcode with a phone. This module turns that photo into decoded,
signature-checked 2D-Doc data.

Why a separate module (and not more code in twod_doc/)?
    twod_doc/ serves the PDF analysis. Keeping the photo path here guarantees
    the PDF path does not change: this module only CALLS the existing decode,
    parse and signature functions.

Why a photo needs its own preparation:
    A PDF page rendered by PyMuPDF is flat, sharp and about 2 Mpx. A phone
    photo is 12-48 Mpx, tilted, slightly blurred, unevenly lit, and often
    stored sideways with an EXIF "rotate me" tag. Fed as-is to libdmtx it is
    slow (and sometimes unreadable).

Privacy: the photo only ever lives in memory. Nothing here writes it to disk
or logs its content (an ID card photo is personal data).

The barcode itself is read by decode.py.
"""
import io
import logging
import time
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError

from src.modules.twod_doc import TwoDocData, parse_twod_doc
from src.modules.twod_doc.crypto import (
    CertificateStore, SignatureCheck, VerdictLevel, signature_verdict, verify_twod_doc_signature,
)
from src.modules.twod_doc.photo.decode import DECODE_DEADLINE_S, Decoder, decode_photo, guard_attempts

logger = logging.getLogger(__name__)

# Longest side, in pixels, of the photo kept in memory (load_photo output).
# Crops around the code are cut from THIS image: with the whole A4 page in
# the frame, a 2D-Doc of ~2 cm is ~400 px here (~9 px per module), but only
# ~130 px (3 px per module, unreadable once slightly blurred) at 2000 px —
# measured on a real tax notice, 2026-11-04.
MAX_PHOTO_SIDE = 4000

# Refuse anything bigger than this BEFORE decoding its pixels. A 48 Mpx phone
# photo passes; a hostile "decompression bomb" (tiny file, gigantic declared
# size) does not.
MAX_PHOTO_PIXELS = 60_000_000


def load_photo(data: bytes, max_side: int = MAX_PHOTO_SIDE) -> Image.Image | None:
    """Turn the bytes of a phone photo into an upright, grayscale image.

    Steps:
        1. Read the declared size from the header only (no pixel decoding yet)
           and refuse absurd sizes.
        2. JPEG only: ask the decoder for a reduced scale (draft), so a 48 Mpx
           photo is decompressed at 1/2, 1/4 or 1/8 directly.
        3. Apply the EXIF orientation tag (phones store the photo sideways
           and only *say* how to rotate it).
        4. Convert to grayscale ("L") and shrink so the longest side is at
           most `max_side`.

    Args:
        data: Raw bytes of the uploaded file (JPEG or PNG).
        max_side: Longest side of the returned image, in pixels.

    Returns:
        A grayscale PIL image, or None if the bytes are not a readable image
        or are too large. Never raises.

    Example:
        >>> img = load_photo(open("avis.jpg", "rb").read())   # 8000x6000 JPEG
        >>> img.size, img.mode
        ((4000, 3000), 'L')
        >>> load_photo(b"not an image") is None
        True
    """
    try:
        # Image.open is lazy: it parses the header (format, size, EXIF) but
        # does not decompress the pixels until .load() or a conversion.
        img = Image.open(io.BytesIO(data))

        width, height = img.size
        if width * height > MAX_PHOTO_PIXELS:
            logger.info("Photo refused: %dx%d exceeds the pixel cap", width, height)
            return None

        # draft() only works on JPEG (it picks a DCT scale >= the requested
        # size). On PNG it is a harmless no-op returning None.
        img.draft("L", (max_side, max_side))

        # Rotate according to EXIF *before* any resize, so width/height are
        # the real ones. Returns a new, loaded image.
        img = ImageOps.exif_transpose(img)

        img = img.convert("L")

        # thumbnail() shrinks in place, keeps the aspect ratio, never enlarges.
        img.thumbnail((max_side, max_side), Image.LANCZOS)
        return img

    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        # Corrupt, truncated or unsupported file: "unreadable image", not a crash.
        logger.info("Photo unreadable: %s", type(exc).__name__)
        return None


# Extra budget for the double-read guard's second read. It only runs after an
# "invalid" or "malformed" signature, which should be rare.
GUARD_DEADLINE_S = 1.5

ScanStatus = Literal["unreadable_image", "no_code", "decoded"]


@dataclass
class PhotoScanResult:
    """Everything the photo view needs to show, and nothing it must not keep.

    Attributes:
        status: "unreadable_image" (not an image / too big), "no_code"
            (no readable 2D-Doc in time) or "decoded".
        twod_doc: The parsed barcode when decoded.
        signature: Outcome of the ECDSA check when decoded.
        invalid_confirmed: For an "invalid" or "malformed" signature only: True
            when a second, independent read of the photo gave the very same
            bytes. An unconfirmed one is shown as neutral, never as an alert.
        attempt: Name of the decode attempt that succeeded (diagnostics).
        guard_attempt: Name of the attempt that produced the second read of
            the double-read guard, None when the guard did not run or read
            nothing.
        elapsed_s: Wall time of the whole scan (diagnostics, benchmarks).
    """
    status: ScanStatus
    twod_doc: TwoDocData | None = None
    signature: SignatureCheck | None = None
    invalid_confirmed: bool = False
    attempt: str | None = None
    guard_attempt: str | None = None
    elapsed_s: float = 0.0


def scan_photo(
    data: bytes,
    *,
    deadline_s: float = DECODE_DEADLINE_S,
    decoder: Decoder | None = None,
    store: CertificateStore | None = None,
) -> PhotoScanResult:
    """Read and verify the 2D-Doc on a phone photo.

    Steps: load_photo -> decode_photo -> parse_twod_doc ->
    verify_twod_doc_signature, plus the double-read guard.

    Double-read guard (anti false positive): the only verdict that accuses a
    document is an "invalid" or "malformed" signature. Before trusting it, the
    photo is read a second time through every OTHER preprocessing
    (guard_attempts). The accusation stands only if both reads give the same
    bytes. It costs nothing on the normal path: it only runs for those two.

    Args:
        data: Raw bytes of the uploaded photo.
        deadline_s: Time budget of the scan, loading included.
        decoder: Injectable for tests (see decode_photo).
        store: Certificate store, injectable for tests (default: committed).

    Returns:
        A PhotoScanResult. Never raises.

    Example:
        >>> r = scan_photo(open("avis.jpg", "rb").read())
        >>> r.status, r.signature.status
        ('decoded', 'valid')
    """
    started = time.monotonic()

    def done(**kwargs) -> PhotoScanResult:
        return PhotoScanResult(elapsed_s=time.monotonic() - started, **kwargs)

    img = load_photo(data)
    if img is None:
        return done(status="unreadable_image")

    # The load already used part of the budget: the decode gets what is left.
    remaining = deadline_s - (time.monotonic() - started)
    found = decode_photo(img, deadline_s=remaining, decoder=decoder)
    if found is None:
        return done(status="no_code")
    text, attempt = found

    twod_doc = parse_twod_doc(text)
    if twod_doc is None:
        # A "DC..." DataMatrix whose header does not parse: nothing we can
        # show or verify. Same advice as no code at all: retake the photo.
        logger.info("Photo decode: DC header found but not parsable")
        return done(status="no_code", attempt=attempt)

    signature = verify_twod_doc_signature(twod_doc, store=store)

    confirmed = False
    guard_attempt = None
    if signature.status in ("invalid", "malformed"):
        second = decode_photo(img, attempts=guard_attempts(attempt),
                              deadline_s=GUARD_DEADLINE_S, decoder=decoder)
        confirmed = second is not None and second[0] == text
        guard_attempt = second[1] if second else None
        logger.info("Photo decode: %s signature, second read %s", signature.status,
                    "confirms" if confirmed else "does not confirm")

    return done(status="decoded", twod_doc=twod_doc, signature=signature,
                invalid_confirmed=confirmed, attempt=attempt,
                guard_attempt=guard_attempt)


def check_code(code: bytes, read_twice: bool, store: CertificateStore | None = None) -> PhotoScanResult:
    """Verify a 2D-Doc that the visitor's browser read: the live scanner.

    Same outcome as scan_photo, without a photo. The double-read guard is in the
    scanner: `read_twice` says it read the same bytes on two camera images.

    Example:
        >>> check_code(b"DC04FR000001...", read_twice=False).signature.status
        'valid'
        >>> check_code(b"PARCEL 1Z999AA10123456784", read_twice=True).status
        'no_code'
    """
    twod_doc = parse_twod_doc(code.decode("latin-1"))
    if twod_doc is None:
        return PhotoScanResult(status="no_code")
    return PhotoScanResult(status="decoded", twod_doc=twod_doc, invalid_confirmed=read_twice, attempt="live",
                           signature=verify_twod_doc_signature(twod_doc, store=store))


def photo_verdict(result: PhotoScanResult) -> tuple[VerdictLevel, str]:
    """Map a scan result to (level, translation key) for the photo view.

    Pure function. A blurry photo is NOT evidence about the document; once the
    code is read, its signature decides (signature_verdict).

    Example:
        >>> photo_verdict(PhotoScanResult(status="no_code"))
        ('neutral', 'photo_no_code')
    """
    if result.status == "unreadable_image":
        return "neutral", "photo_unreadable"
    if result.status == "no_code" or result.signature is None:
        return "neutral", "photo_no_code"
    return signature_verdict(result.signature.status, result.invalid_confirmed)
