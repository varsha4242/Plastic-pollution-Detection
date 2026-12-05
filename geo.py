"""GPS helpers: read real coordinates from drone-image EXIF, or produce a
STABLE simulated coordinate for images that have none.

Real-data check: outputs/uploads/DJI_0023.jpg (one of your own uploads) carries
GPS EXIF as (deg, minutes, 0.0) -- DJI's decimal-minutes style -- which the
standard deg + min/60 + sec/3600 formula handles."""
import hashlib
from typing import Optional, Tuple

import numpy as np

DEFAULT_CENTER = (12.9716, 77.5946)


def _to_deg(v) -> float:
    d, m, s = [float(x) for x in v]
    return d + m / 60.0 + s / 3600.0


def extract_gps(image_path: str) -> Optional[Tuple[float, float]]:
    """(lat, lon) in decimal degrees from EXIF, or None if the image has no GPS."""
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            gps = im.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        lat, lon = _to_deg(gps[2]), _to_deg(gps[4])
        if str(gps.get(1, "N")).upper().startswith("S"):
            lat = -lat
        if str(gps.get(3, "E")).upper().startswith("W"):
            lon = -lon
        if abs(lat) < 1e-6 and abs(lon) < 1e-6:          # (0,0) = "no fix" on many drones
            return None
        return round(lat, 6), round(lon, 6)
    except Exception:
        return None


def simulated_coordinate(key: str, center=DEFAULT_CENTER, spread_km: float = 1.5) -> Tuple[float, float]:
    """Deterministic per-image synthetic coordinate (same key -> same point, no
    matter how many other images exist). ALWAYS flag the result simulated."""
    seed = int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    deg = spread_km / 111.0
    lat = center[0] + rng.normal(0, deg / 2)
    lon = center[1] + rng.normal(0, deg / 2) / max(np.cos(np.radians(center[0])), 0.2)
    return float(lat), float(lon)
