"""Image preparation, shared by the notebook and the app so both treat scans the same way."""
import numpy as np
import pydicom

HU_CENTER, HU_WIDTH = -600, 1500      # lung window
PATCH_SIZE = 128                      # default patch width in pixels


def hu_image(source):
    """Read one DICOM slice and convert the raw pixels to Hounsfield Units."""
    ds = pydicom.dcmread(source)
    pixels = ds.pixel_array.astype(np.float32)
    return pixels * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))


def normalize_ct(image, center=HU_CENTER, width=HU_WIDTH):
    """Apply the lung window and scale the image to 0-1."""
    low = center - width / 2
    return np.clip((image - low) / width, 0, 1).astype(np.float32)


def crop_patch(image, x, y, size=PATCH_SIZE):
    """Cut a size x size square centred on column x, row y."""
    x, y = int(round(float(x))), int(round(float(y)))
    if not (0 <= y < image.shape[0] and 0 <= x < image.shape[1]):
        return None
    padded = np.pad(image, size // 2, mode="constant")
    return padded[y:y + size, x:x + size]
