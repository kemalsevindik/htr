import argparse
import os
import random

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from alphabet import NUM_CLASSES, BLANK_IDX, decode_greedy, edit_distance
from dataset import IAMDataset, MAX_WIDTH, collate_fn, load_iam_annotations
from model import CRNN

SEQ_LEN = MAX_WIDTH // 4 - 1


def split_samples(samples, val_ratio, seed):
    rng = random.Random(seed)
    shuffled = samples[:]
    rng.shuffle(shuffled)
    val_size = int(len(shuffled) * val_ratio)
    return shuffled[val_size:], shuffled[:val_size]


def evaluate(model, loader, device):
    model.eval()
    total_dist = 0
    total_chars = 0
    with torch.no_grad():
        for images, targets, target_lengths, texts in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(2).permute(1, 0).cpu().tolist()
            for pred, text in zip(preds, texts):
                hyp = decode_greedy(pred)
                total_dist += edit_distance(hyp, text)
                total_chars += len(text)
    model.train()
    return total_dist / max(1, total_chars)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--checkpoint-dir", default="../checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = load_iam_annotations(args.annotation, args.images_root)
    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed)

    train_loader = DataLoader(
        IAMDataset(train_samples), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        IAMDataset(val_samples), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
    )

    model = CRNN(NUM_CLASSES).to(device)
    criterion = torch.nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_cer = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for images, targets, target_lengths, _ in progress:
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            log_probs = logits.log_softmax(2)
            input_lengths = torch.full((images.size(0),), SEQ_LEN, dtype=torch.long)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=running_loss / (progress.n + 1))

        cer = evaluate(model, val_loader, device)
        print(f"epoch {epoch}: val CER = {cer:.4f}")

        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "last.pt"))
        if cer < best_cer:
            best_cer = cer
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "best.pt"))


if __name__ == "__main__":
    main()
