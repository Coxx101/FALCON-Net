import cv2
import hashlib
from pathlib import Path
import numpy as np
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from random import random, choice
from io import BytesIO
from PIL import (
    Image,
    ImageFile,
    ImageFilter,
)
from scipy.ndimage import gaussian_filter
from torchvision.transforms import InterpolationMode


ImageFile.LOAD_TRUNCATED_IMAGES = True


if hasattr(Image, "Resampling"):
    PIL_BICUBIC = Image.Resampling.BICUBIC
else:
    PIL_BICUBIC = Image.BICUBIC


class PathAwareImageFolder(datasets.ImageFolder):

    def __init__(
        self,
        root,
        path_aware_transform=None,
        transform=None,
        target_transform=None,
    ):
        super().__init__(
            root,
            transform=None,
            target_transform=target_transform,
        )

        self.path_aware_transform = path_aware_transform
        self.standard_transform = transform

    def __getitem__(self, index):
        path, target = self.samples[index]

        sample = self.loader(path)

        if self.path_aware_transform is not None:
            sample = self.path_aware_transform(
                sample,
                path,
            )

        if self.standard_transform is not None:
            sample = self.standard_transform(
                sample
            )

        if self.target_transform is not None:
            target = self.target_transform(
                target
            )

        return sample, target


def dataset_folder(opt, root):
    if opt.mode == "binary":
        return binary_dataset(opt, root)

    if opt.mode == "filename":
        return FileNameDataset(opt, root)

    raise ValueError(
        "opt.mode needs to be binary or filename."
    )


def binary_dataset(opt, root):
    if opt.isTrain:
        crop_func = transforms.RandomCrop(
            opt.cropSize
        )
    elif getattr(opt, "no_crop", False):
        crop_func = transforms.Lambda(
            lambda img: img
        )
    else:
        crop_func = transforms.CenterCrop(
            opt.cropSize
        )

    if (
        opt.isTrain
        and not getattr(opt, "no_flip", False)
    ):
        flip_func = transforms.RandomHorizontalFlip()
    else:
        flip_func = transforms.Lambda(
            lambda img: img
        )

    if (
        not opt.isTrain
        and getattr(opt, "no_resize", False)
    ):
        rz_func = transforms.Lambda(
            lambda img: img
        )
    else:
        rz_func = transforms.Resize(
            (opt.loadSize, opt.loadSize)
        )

    dset = PathAwareImageFolder(
        root,
        path_aware_transform=(
            lambda img, path: data_augment(
                img,
                opt,
                path=path,
            )
        ),
        transform=transforms.Compose([
            rz_func,
            crop_func,
            flip_func,
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    )

    return dset


class FileNameDataset(datasets.ImageFolder):
    def name(self):
        return "FileNameDataset"

    def __init__(self, opt, root):
        self.opt = opt
        super().__init__(root)

    def __getitem__(self, index):
        path, _ = self.samples[index]
        return path


def data_augment(img, opt, path=None):
    img_pil = img.convert("RGB")

    random_crop_val = float(
        getattr(opt, "random_crop_val", 1.0)
    )

    if abs(random_crop_val - 1.0) > 1e-8:
        random_crop_seed = int(
            getattr(opt, "random_crop_seed", 100)
        )

        img_pil = deterministic_random_crop_resize(
            img_pil,
            retain_ratio=random_crop_val,
            base_seed=random_crop_seed,
            path=path,
        )

    blur_sigma = float(
        getattr(opt, "blur_val", 0.0)
    )

    if blur_sigma > 0.0:
        img_pil = img_pil.filter(
            ImageFilter.GaussianBlur(
                radius=blur_sigma
            )
        )

    resize_scale = float(
        getattr(opt, "resize_val", 1.0)
    )

    if abs(resize_scale - 1.0) > 1e-8:
        width, height = img_pil.size

        new_width = max(
            1,
            int(round(width * resize_scale))
        )
        new_height = max(
            1,
            int(round(height * resize_scale))
        )

        img_pil = img_pil.resize(
            (new_width, new_height),
            resample=PIL_BICUBIC,
        )

        img_pil = img_pil.resize(
            (width, height),
            resample=PIL_BICUBIC,
        )

    img_array = np.array(
        img_pil,
        dtype=np.uint8,
        copy=True,
    )

    blur_prob = float(
        getattr(opt, "blur_prob", 0.0)
    )

    if (
        blur_prob > 0.0
        and random() < blur_prob
    ):
        sigma = sample_continuous(
            opt.blur_sig
        )

        gaussian_blur(
            img_array,
            sigma,
        )

    jpg_prob = float(
        getattr(opt, "jpg_prob", 0.0)
    )

    if (
        jpg_prob > 0.0
        and random() < jpg_prob
    ):
        method = sample_discrete(
            opt.jpg_method
        )

        quality = sample_discrete(
            opt.jpg_qual
        )

        img_array = jpeg_from_key(
            img_array,
            quality,
            method,
        )

    return Image.fromarray(
        img_array.astype(np.uint8),
        mode="RGB",
    )


def deterministic_random_crop_resize(
    img_pil,
    retain_ratio,
    base_seed=100,
    path=None,
):
    img_pil = img_pil.convert("RGB")
    retain_ratio = float(retain_ratio)

    if abs(retain_ratio - 1.0) < 1e-8:
        return img_pil

    if not 0.0 < retain_ratio <= 1.0:
        raise ValueError(
            "random_crop_val must be in (0, 1], "
            f"but got {retain_ratio}"
        )

    width, height = img_pil.size

    crop_width = max(
        1,
        int(round(width * retain_ratio)),
    )

    crop_height = max(
        1,
        int(round(height * retain_ratio)),
    )

    max_left = max(
        0,
        width - crop_width,
    )

    max_top = max(
        0,
        height - crop_height,
    )

    path_text = (
        str(Path(path).resolve())
        if path is not None
        else "unknown_path"
    )

    seed_token = (
        f"{int(base_seed)}|"
        f"{path_text}|"
        f"{retain_ratio:.8f}"
    ).encode("utf-8")

    digest = hashlib.sha256(
        seed_token
    ).digest()

    seed = int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    )

    rng = np.random.default_rng(
        seed
    )

    left = (
        int(rng.integers(0, max_left + 1))
        if max_left > 0
        else 0
    )

    top = (
        int(rng.integers(0, max_top + 1))
        if max_top > 0
        else 0
    )

    cropped = img_pil.crop(
        (
            left,
            top,
            left + crop_width,
            top + crop_height,
        )
    )

    return cropped.resize(
        (width, height),
        resample=PIL_BICUBIC,
    )


def sample_continuous(values):
    if isinstance(values, (int, float)):
        return float(values)

    if len(values) == 1:
        return values[0]

    if len(values) == 2:
        value_range = values[1] - values[0]
        return random() * value_range + values[0]

    raise ValueError(
        "Length of iterable values should be 1 or 2."
    )


def sample_discrete(values):
    if isinstance(values, (int, float, str)):
        return values

    if len(values) == 1:
        return values[0]

    return choice(values)


def gaussian_blur(img, sigma):
    sigma = float(sigma)

    gaussian_filter(
        img[:, :, 0],
        output=img[:, :, 0],
        sigma=sigma,
    )

    gaussian_filter(
        img[:, :, 1],
        output=img[:, :, 1],
        sigma=sigma,
    )

    gaussian_filter(
        img[:, :, 2],
        output=img[:, :, 2],
        sigma=sigma,
    )


def cv2_jpg(img, compress_val):
    img_bgr = img[:, :, ::-1]

    encode_param = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        int(compress_val),
    ]

    success, encoded_img = cv2.imencode(
        ".jpg",
        img_bgr,
        encode_param,
    )

    if not success:
        return img

    decoded_img = cv2.imdecode(
        encoded_img,
        1,
    )

    return decoded_img[:, :, ::-1]


def pil_jpg(img, compress_val):
    output = BytesIO()

    img_pil = Image.fromarray(
        img.astype(np.uint8),
        mode="RGB",
    )

    img_pil.save(
        output,
        format="JPEG",
        quality=int(compress_val),
    )

    output.seek(0)

    with Image.open(output) as decoded:
        decoded_img = decoded.convert("RGB")
        result = np.array(
            decoded_img,
            dtype=np.uint8,
            copy=True,
        )

    output.close()

    return result


jpeg_dict = {
    "cv2": cv2_jpg,
    "pil": pil_jpg,
}


def jpeg_from_key(
    img,
    compress_val,
    key,
):
    if key not in jpeg_dict:
        raise ValueError(
            f"Unsupported JPEG method: {key}"
        )

    method = jpeg_dict[key]

    return method(
        img,
        compress_val,
    )


rz_dict = {
    "bilinear": InterpolationMode.BILINEAR,
    "bicubic": InterpolationMode.BICUBIC,
    "lanczos": InterpolationMode.LANCZOS,
    "nearest": InterpolationMode.NEAREST,
}


def custom_resize(img, opt):
    interpolation_name = sample_discrete(
        opt.rz_interp
    )

    if interpolation_name not in rz_dict:
        raise ValueError(
            f"Unsupported resize interpolation: "
            f"{interpolation_name}"
        )

    return TF.resize(
        img,
        (opt.loadSize, opt.loadSize),
        interpolation=rz_dict[
            interpolation_name
        ],
    )
