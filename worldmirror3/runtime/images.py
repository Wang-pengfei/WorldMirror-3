"""Image resizing and tensor batching for inference."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import torch
from PIL import Image
from torchvision import transforms


def _handle_alpha_channel(img_data):
    """Process RGBA images by blending with white background."""
    if img_data.mode == 'RGBA':
        white_bg = Image.new('RGBA', img_data.size, (255, 255, 255, 255))
        img_data = Image.alpha_composite(white_bg, img_data)
    return img_data.convert('RGB')


def load_rgb_image(path):
    """Read the same full frame for model input, sky segmentation and image export.

    Rounding a resized side to the patch grid changes the aspect ratio slightly;
    it does not remove any source pixels from the field of view.
    """
    with Image.open(path) as source:
        image = _handle_alpha_channel(source)
    # Pillow otherwise forwards source EXIF (including possible location data)
    # into PNG previews in the downloadable result.
    image.info.clear()
    return image


def _calculate_resize_dims(orig_w, orig_h, max_dim, resize_strategy, patch_size=14):
    """Calculate new dimensions based on resize strategy."""
    if resize_strategy == 'pad':
        if orig_w >= orig_h:
            new_w = max_dim
            new_h = round(orig_h * (new_w / orig_w) / patch_size) * patch_size
        else:
            new_h = max_dim
            new_w = round(orig_w * (new_h / orig_h) / patch_size) * patch_size
    elif orig_w >= orig_h:
        new_w = max_dim
        new_h = round(orig_h * (new_w / orig_w) / patch_size) * patch_size
    else:
        new_h = max_dim
        new_w = round(orig_w * (new_h / orig_h) / patch_size) * patch_size
    return (max(patch_size, new_w), max(patch_size, new_h))


def _apply_padding(tensor_img, target_dim):
    """Apply padding to make tensor square."""
    h_pad = target_dim - tensor_img.shape[1]
    w_pad = target_dim - tensor_img.shape[2]
    if h_pad > 0 or w_pad > 0:
        pad_top, pad_bottom = (h_pad // 2, h_pad - h_pad // 2)
        pad_left, pad_right = (w_pad // 2, w_pad - w_pad // 2)
        return torch.nn.functional.pad(tensor_img, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=1.0)
    return tensor_img


def prepare_images_to_tensor(file_paths, resize_strategy='crop', target_size=518, patch_size=14):
    """Process image files into uniform tensor batch for model input."""
    if not file_paths:
        raise ValueError('At least 1 image is required')
    if resize_strategy not in ['crop', 'pad']:
        raise ValueError("Strategy must be 'crop' or 'pad'")
    tensor_list = []
    converter = transforms.ToTensor()

    def _load_resized(file_path):
        with load_rgb_image(file_path) as image:
            width, height = _calculate_resize_dims(
                *image.size, target_size, resize_strategy, patch_size)
            return image.resize((width, height), Image.Resampling.BICUBIC)
    workers = max(1, min(len(file_paths), int(os.environ.get('WORLDMIRROR_IMAGE_WORKERS', '4'))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = iter(file_paths)
        pending = deque((pool.submit(_load_resized, path)
                        for _, path in zip(range(workers * 2), paths)))
        try:
            while pending:
                image = pending.popleft().result()
                try:
                    new_w, new_h = image.size
                    tensor_img = converter(image)
                finally:
                    image.close()
                if resize_strategy == 'crop':
                    if new_h > target_size:
                        crop_start = (new_h - target_size) // 2
                        tensor_img = tensor_img[:, crop_start:crop_start + target_size, :]
                    if new_w > target_size:
                        crop_start = (new_w - target_size) // 2
                        tensor_img = tensor_img[:, :, crop_start:crop_start + target_size]
                if resize_strategy == 'pad':
                    tensor_img = _apply_padding(tensor_img, target_size)
                tensor_list.append(tensor_img)
                next_path = next(paths, None)
                if next_path is not None:
                    pending.append(pool.submit(_load_resized, next_path))
        finally:
            for future in pending:
                future.cancel()
    shapes = set(((t.shape[1], t.shape[2]) for t in tensor_list))
    if len(shapes) > 1:
        raise ValueError(
            f'Input images have inconsistent resolutions after preprocessing: {shapes}. All input images must have the same aspect ratio.')
    batch_tensor = torch.stack(tensor_list)
    if batch_tensor.dim() == 3:
        batch_tensor = batch_tensor.unsqueeze(0)
    return batch_tensor.unsqueeze(0)
