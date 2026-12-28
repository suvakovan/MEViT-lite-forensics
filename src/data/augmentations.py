"""RGB preprocessing; torch/Albumentations are loaded only by training APIs."""
import os
import numpy as np
from .validation import positive_int, validate_rgb_uint8

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_for_onnx(crop_rgb_224: np.ndarray, flip: bool = False) -> np.ndarray:
    validate_rgb_uint8(crop_rgb_224, (224, 224, 3))
    if not isinstance(flip, (bool, np.bool_)):
        raise ValueError("flip must be boolean")
    crop = crop_rgb_224[:, ::-1] if flip else crop_rgb_224
    return np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)


def preprocess_tta_pair_for_onnx(crop_rgb_224: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate((preprocess_for_onnx(crop_rgb_224),
                                               preprocess_for_onnx(crop_rgb_224, True)), axis=0))


def _libraries():
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    return A, ToTensorV2


def _shared_ops(A):
    return [
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5), p=1),
                 A.MotionBlur(blur_limit=3, p=1)], p=0.25),
        A.Downscale(scale_range=(0.5, 0.85), p=0.25),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02, p=0.3),
    ]


def get_train_transforms(img_size: int = 224, seed: int = 42):
    img_size = positive_int(img_size, "img_size")
    A, ToTensorV2 = _libraries()
    return A.Compose([A.Resize(img_size, img_size),
                      A.ImageCompression(quality_range=(40, 95), p=0.6),
                      *_shared_ops(A), A.ToFloat(max_value=255.0), ToTensorV2()], seed=seed)


def get_val_transforms(img_size: int = 224):
    img_size = positive_int(img_size, "img_size")
    A, ToTensorV2 = _libraries()
    return A.Compose([A.Resize(img_size, img_size), A.ToFloat(max_value=255.0), ToTensorV2()])


def get_jpeg_stress_transform(quality: int, img_size: int = 224):
    """QF 100 is still recompressed JPEG; get_val_transforms is the untouched baseline."""
    quality = positive_int(quality, "quality")
    if quality > 100:
        raise ValueError("JPEG quality must be between 1 and 100")
    img_size = positive_int(img_size, "img_size")
    A, ToTensorV2 = _libraries()
    return A.Compose([A.Resize(img_size, img_size),
                      A.ImageCompression(quality_range=(quality, quality), p=1),
                      A.ToFloat(max_value=255.0), ToTensorV2()])


def transforms(training=False):
    return get_train_transforms() if training else get_val_transforms()


class PairedTrainingViews:
    """Picklable shared augmentation. Optional real compressed partner is not re-JPEGed."""
    def __init__(self, seed=42, img_size=224):
        img_size = positive_int(img_size, "img_size")
        A, ToTensorV2 = _libraries()
        self.shared = A.Compose([A.Resize(img_size, img_size), *_shared_ops(A)],
                                additional_targets={"compressed": "image"}, seed=seed)
        self.jpeg = A.Compose([A.ImageCompression(quality_range=(40, 95), p=1)], seed=seed)
        self.tensor = A.Compose([A.ToFloat(max_value=255.0), ToTensorV2()])

    def set_random_seed(self, seed):
        self.shared.set_random_seed(seed)
        self.jpeg.set_random_seed(seed)
        self.tensor.set_random_seed(seed)

    def __call__(self, image, compressed_image=None):
        validate_rgb_uint8(image)
        if compressed_image is None:
            clean = self.shared(image=image)["image"]
            compressed = self.jpeg(image=clean)["image"]
        else:
            validate_rgb_uint8(compressed_image)
            if image.shape != compressed_image.shape:
                raise ValueError("Clean/compressed partners must have matching spatial shape")
            result = self.shared(image=image, compressed=compressed_image)
            clean, compressed = result["image"], result["compressed"]
        return self.tensor(image=clean)["image"], self.tensor(image=compressed)["image"]


def training_views(seed=42):
    return PairedTrainingViews(seed=seed)
