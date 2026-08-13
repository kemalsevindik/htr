import argparse

import numpy as np
import torch
from PIL import Image

from alphabet import NUM_CLASSES, decode_greedy
from dataset import resize_and_pad
from model import CRNN


def load_image_tensor(image_path):
    image = Image.open(image_path).convert("L")
    image = resize_and_pad(image)
    array = 255 - np.array(image, dtype=np.float32)
    tensor = torch.from_numpy(array / 255.0).unsqueeze(0).unsqueeze(0)
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CRNN(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    tensor = load_image_tensor(args.image).to(device)
    with torch.no_grad():
        logits = model(tensor)
    pred = logits.argmax(2).squeeze(1).cpu().tolist()
    print(decode_greedy(pred))


if __name__ == "__main__":
    main()
