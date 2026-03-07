import cv2
import numpy as np

IMG_SIZE = 224

def load_image(path: str) -> np.ndarray:
    """Load an image from disk as BGR uint8."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return img

def to_silhouette(img: np.ndarray) -> np.ndarray:
    """
    Very simple 'silhouette' from background:
    - convert to grayscale
    - blur
    - global threshold
    Returns a binary mask in [0,1] float32.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = mask.astype(np.float32) / 255.0
    return mask

def resize_to_model(mask: np.ndarray) -> np.ndarray:
    """Resize a single‑channel mask to IMG_SIZE x IMG_SIZE."""
    return cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

def make_two_channel_input(mask: np.ndarray) -> np.ndarray:
    """
    Stack silhouette + fake depth into shape (2, H, W) in float32.
    For now, we just duplicate the silhouette as a placeholder depth map.
    """
    sil = mask
    depth = mask  # TODO: replace with real depth later
    stacked = np.stack([sil, depth], axis=0)  # (2, H, W)
    return stacked.astype(np.float32)

def preprocess_image(path: str) -> np.ndarray:
    """
    Full pipeline: load -> silhouette -> resize -> 2‑channel stack.
    Output: np.ndarray of shape (2, 224, 224) in [0,1] float32.
    """
    img = load_image(path)
    mask = to_silhouette(img)
    mask = resize_to_model(mask)
    two_ch = make_two_channel_input(mask)
    return two_ch
