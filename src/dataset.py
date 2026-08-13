import html
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from alphabet import encode

IMG_HEIGHT = 32
MAX_WIDTH = 192


def _index_images(images_root):
    index = {}
    for dirpath, _, filenames in os.walk(images_root):
        for name in filenames:
            if name.lower().endswith(".png"):
                index[name[:-4]] = os.path.join(dirpath, name)
    return index


MAX_TRANSCRIPTION_LEN = 30


def _clean_transcription(text):
    text = html.unescape(text)
    if not text or len(text) > MAX_TRANSCRIPTION_LEN:
        return None
    return text


def _load_gt_file(annotation_path, images_root):
    samples = []
    with open(annotation_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rel_path, raw_transcription = line.split("\t")
            transcription = _clean_transcription(raw_transcription)
            if transcription is None:
                continue
            image_path = os.path.join(images_root, *rel_path.split("/"))
            samples.append((image_path, transcription))
    return samples


def _load_legacy_iam(annotation_path, images_root):
    image_index = _index_images(images_root)
    samples = []
    with open(annotation_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(" ")
            item_id, status = parts[0], parts[1]
            if status != "ok":
                continue
            transcription = _clean_transcription(parts[-1].replace("|", " "))
            if transcription is None:
                continue
            image_path = image_index.get(item_id)
            if image_path is None:
                continue
            samples.append((image_path, transcription))
    return samples


def load_iam_annotations(annotation_path, images_root):
    with open(annotation_path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    if "\t" in first_line:
        return _load_gt_file(annotation_path, images_root)
    return _load_legacy_iam(annotation_path, images_root)


def resize_and_pad(image, target_height=IMG_HEIGHT, max_width=MAX_WIDTH):
    w, h = image.size
    new_w = max(1, int(w * target_height / h))
    new_w = min(new_w, max_width)
    image = image.resize((new_w, target_height), Image.BILINEAR)
    canvas = Image.new("L", (max_width, target_height), color=255)
    canvas.paste(image, (0, 0))
    return canvas


class IAMDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, transcription = self.samples[idx]
        image = Image.open(image_path).convert("L")
        image = resize_and_pad(image)
        array = 255 - np.array(image, dtype=np.float32)
        tensor = torch.from_numpy(array / 255.0).unsqueeze(0)
        target = torch.LongTensor(encode(transcription))
        return tensor, target, transcription


def collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    targets = torch.cat([item[1] for item in batch])
    target_lengths = torch.LongTensor([len(item[1]) for item in batch])
    texts = [item[2] for item in batch]
    return images, targets, target_lengths, texts
