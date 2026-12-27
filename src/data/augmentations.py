import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import albumentations as A
from albumentations.pytorch import ToTensorV2


def transforms(training=False):
    ops = (
        [
            A.ImageCompression(quality_range=(40, 95), p=0.6),
            A.OneOf([A.GaussianBlur(p=1), A.MotionBlur(p=1)], p=0.25),
            A.Downscale(scale_range=(0.5, 0.85), p=0.25),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(p=0.3),
        ]
        if training
        else []
    )
    return A.Compose([*ops, A.ToFloat(max_value=255), ToTensorV2()])


def training_views(seed=None):
    """Return a callable making paired c23/original and JPEG views of a uint8 RGB crop."""
    shared = A.Compose(
        [
            A.OneOf([A.GaussianBlur(p=1), A.MotionBlur(p=1)], p=0.25),
            A.Downscale(scale_range=(0.5, 0.85), p=0.25),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(p=0.3),
        ],
        seed=seed,
    )
    jpeg = A.Compose([A.ImageCompression(quality_range=(40, 95), p=1)], seed=seed)
    tensor = transforms(False)

    def pair(image):
        clean = shared(image=image)["image"]
        compressed = jpeg(image=clean)["image"]
        return tensor(image=clean)["image"], tensor(image=compressed)["image"]

    return pair
