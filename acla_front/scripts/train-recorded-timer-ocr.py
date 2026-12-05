"""Train the offline timer field recognizer on synthetic digit crops (PyTorch, Pillow, NumPy, ONNX)."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
from torch import nn


WIDTH, HEIGHT = 64, 24
SYMBOLS = "0123456789"
TRAIN_FONTS = (
    "arial.ttf", "arialbd.ttf", "bahnschrift.ttf", "calibri.ttf", "calibrib.ttf",
    "consola.ttf", "consolab.ttf", "cour.ttf", "impact.ttf", "segoeui.ttf",
    "segoeuib.ttf", "tahoma.ttf", "times.ttf", "trebuc.ttf", "verdana.ttf",
    "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf",
    "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationMono-Regular.ttf",
)
VALIDATION_FONTS = ("CascadiaMono.ttf", "framd.ttf", "corbelb.ttf", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf")


@lru_cache(maxsize=None)
def font_at(path, size):
    return ImageFont.truetype(str(path), size)


def draw_sample(rng, fonts):
    if rng.random() < 0.08:
        label = ""
        rendered = rng.choice(["", ":", ".", "-", "--", "---", "PIT", "N/A"])
    else:
        length = int(rng.choice([1, 2, 3], p=[0.23, 0.37, 0.40]))
        label = f"{rng.integers(0, 10 ** length):0{length}d}"
        rendered = label
    font = font_at(rng.choice(fonts), int(rng.integers(18, 52)))
    left, top, right, bottom = font.getbbox(rendered or "0")
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), rendered, font=font, fill=255)
    foreground = rng.integers(140, 256)
    background = rng.integers(0, 105)
    if rng.random() < 0.4:
        foreground, background = 255 - foreground, 255 - background

    # Resize a tight or loose crop independently in both axes, as the browser does.
    width = int(rng.integers(38, WIDTH + 1))
    height = int(rng.integers(14, HEIGHT + 1))
    pos = (int(rng.integers(0, WIDTH - width + 1)), int(rng.integers(0, HEIGHT - height + 1)))
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)
    panel = Image.new("L", (WIDTH, HEIGHT), int(background))
    if rng.random() < 0.40:
        # Low-frequency scenery visible through a translucent HUD panel.
        texture = np.clip(rng.normal(background, 35, (4, 10)), 0, 255).astype(np.uint8)
        panel = Image.fromarray(texture).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    if rng.random() < 0.34:
        panel.paste(int(background), (pos[0] + 1, pos[1] + 1), mask)
    panel.paste(int(foreground), pos, mask)
    if rng.random() < 0.38:
        # Simulate small text resampled during video encoding or display scaling.
        shrink = float(rng.uniform(0.42, 1.0))
        panel = panel.resize((round(WIDTH * shrink), round(HEIGHT * shrink)), Image.Resampling.BILINEAR)
        panel = panel.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    if rng.random() < 0.18:
        panel = panel.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.25, 0.7))))
    return np.asarray(panel), label


def make_samples(count, fonts, seed):
    rng = np.random.default_rng(seed)
    images, labels = zip(*(draw_sample(rng, fonts) for _ in range(count)))
    return torch.from_numpy(np.stack(images)[:, None]), labels


def block(in_channels, out_channels, pool):
    return [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(), nn.MaxPool2d(pool)]


def build_model():
    return nn.Sequential(
        *block(1, 12, (2, 2)), *block(12, 24, (2, 2)), *block(24, 32, (2, 1)),
        nn.Conv2d(32, 48, (3, 5), padding=(0, 2)), nn.ReLU(),
        nn.Conv2d(48, len(SYMBOLS) + 1, (1, 5), padding=(0, 2)),
    )


def normalize(images):
    return images.float().div(255).contiguous(memory_format=torch.channels_last)


def decode(sequence):
    return "".join(SYMBOLS[token - 1] for i, token in enumerate(sequence)
                   if token and (i == 0 or token != sequence[i - 1]))


@torch.inference_mode()
def evaluate(model, images, labels):
    model.eval()
    sequences = [model(normalize(batch)).squeeze(2).argmax(dim=1) for batch in images.split(128)]
    return sum(decode(sequence) == label for sequence, label in zip(torch.cat(sequences).tolist(), labels)) / len(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--samples", type=int, default=18000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "public/recorded-timer-ocr.onnx")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(218)
    by_name = {file.name: file for file in args.fonts.rglob("*.ttf")}
    train_fonts = [by_name[name] for name in TRAIN_FONTS if name in by_name]
    validation_fonts = [by_name[name] for name in VALIDATION_FONTS if name in by_name]
    if not train_fonts or not validation_fonts:
        parser.error("The fonts directory must include supported training and holdout fonts.")

    images, labels = make_samples(args.samples, train_fonts, 211)
    validation_images, validation_labels = make_samples(1200, validation_fonts, 216)
    fit_images, fit_labels = make_samples(1200, train_fonts, 220)
    targets = [torch.tensor([SYMBOLS.index(char) + 1 for char in label], dtype=torch.long) for label in labels]
    model = build_model().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0003)
    criterion = nn.CTCLoss(zero_infinity=True)
    best_score = -1
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        batches = torch.randperm(len(images)).split(96)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            output = model(normalize(images[batch])).squeeze(2).permute(2, 0, 1).log_softmax(dim=2)
            lengths = torch.full((len(batch),), output.size(0), dtype=torch.long)
            batch_targets = [targets[index] for index in batch.tolist()]
            target_lengths = torch.tensor([len(target) for target in batch_targets], dtype=torch.long)
            loss = criterion(output, torch.cat(batch_targets), lengths, target_lengths)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        fit_score = evaluate(model, fit_images, fit_labels)
        held_out_score = evaluate(model, validation_images, validation_labels)
        print(f"Epoch {epoch + 1}: loss {total_loss / len(batches):.3f}, "
              f"exact reads {fit_score:.1%} familiar fonts / {held_out_score:.1%} holdout fonts", flush=True)
        if held_out_score > best_score:
            best_score = held_out_score
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.onnx.export(model, torch.zeros((1, 1, HEIGHT, WIDTH)), str(args.output),
                              input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
