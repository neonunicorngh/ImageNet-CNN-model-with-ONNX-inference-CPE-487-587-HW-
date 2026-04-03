import os
import sys
import time
import argparse
import random
import subprocess

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_from_disk

import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from deepl import ImageNetCNN, CNNTrainer


def get_best_gpu(strategy="utilization"):
    """
    Select best GPU from GPU 1 to 7 only.
    """
    if not torch.cuda.is_available():
        return None

    gpu_count = torch.cuda.device_count()
    allowed_gpus = list(range(1, gpu_count))

    if len(allowed_gpus) == 0:
        return None

    if strategy == "memory":
        free_mem = []
        for i in allowed_gpus:
            free, total = torch.cuda.mem_get_info(i)
            free_mem.append(free)
        return allowed_gpus[free_mem.index(max(free_mem))]

    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True
    )
    utilizations = [int(x.strip()) for x in result.stdout.strip().split("\n")]
    allowed_utils = [utilizations[i] for i in allowed_gpus]
    return allowed_gpus[allowed_utils.index(min(allowed_utils))]


def parse_args():
    parser = argparse.ArgumentParser(description="ImageNet CNN implementation")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--train_ratio", type=float, default=0.002)
    parser.add_argument("--val_ratio", type=float, default=0.002)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="outputs")
    return parser.parse_args()


def save_example_image(dataset, class_names, save_path, title_prefix):
    example = dataset[0]
    image = example["image"]
    label_id = example["label"]

    full_label = class_names[label_id]
    primary_name = full_label.split(",")[0].strip()

    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    plt.title(f"{title_prefix}\nID {label_id}: {primary_name}\n({full_label})", fontsize=10)
    plt.axis("off")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device_id = get_best_gpu(strategy="utilization")
    if device_id is not None:
        device = torch.device(f"cuda:{device_id}")
        print(f"Selected GPU: {device_id}")
    else:
        device = torch.device("cpu")
        print("CUDA not available, using CPU.")

    dataset = load_from_disk("/data/CPE_487-587/imagenet-1k-arrow")

    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]

    num_classes = len(train_dataset.features["label"].names)
    class_names = train_dataset.features["label"].names

    print(f"Number of classes: {num_classes}")
    print(f"Original train size: {len(train_dataset)}")
    print(f"Original validation size: {len(val_dataset)}")

    train_size = int(len(train_dataset) * args.train_ratio)
    val_size = int(len(val_dataset) * args.val_ratio)

    train_dataset_small = train_dataset.select(range(train_size))
    val_dataset_small = val_dataset.select(range(val_size))

    print(f"Subset train size: {len(train_dataset_small)}")
    print(f"Subset validation size: {len(val_dataset_small)}")

    save_example_image(
        train_dataset_small,
        class_names,
        os.path.join(args.output_dir, "example_train_image.png"),
        "Example Training Image"
    )

    save_example_image(
        val_dataset_small,
        class_names,
        os.path.join(args.output_dir, "example_validation_image.png"),
        "Example Validation Image"
    )

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    def preprocess_train(examples):
        images = [train_transform(img.convert("RGB")) for img in examples["image"]]
        labels = examples["label"]
        return {
            "pixel_values": images,
            "labels": labels
        }

    def preprocess_val(examples):
        images = [val_transform(img.convert("RGB")) for img in examples["image"]]
        labels = examples["label"]
        return {
            "pixel_values": images,
            "labels": labels
        }

    train_dataset_small = train_dataset_small.with_transform(preprocess_train)
    val_dataset_small = val_dataset_small.with_transform(preprocess_val)

    def collate_fn(batch):
        pixel_values = torch.stack([item["pixel_values"] for item in batch])
        labels = torch.tensor([item["labels"] for item in batch])
        return {
            "pixel_values": pixel_values,
            "labels": labels
        }

    train_loader = DataLoader(
        train_dataset_small,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset_small,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn
    )

    model = ImageNetCNN(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01,
        momentum=0.9,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=30,
        gamma=0.1
    )

    trainer = CNNTrainer(
        model=model,
        device=device,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler
    )

    start_time = time.time()

    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        save_dir=args.output_dir
    )

    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed / 60:.2f} minutes")

    epochs = list(range(1, args.epochs + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_losses"], label="Train Loss")
    plt.plot(epochs, history["train_accuracies"], label="Train Accuracy")
    plt.plot(epochs, history["val_accuracies"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training Loss and Accuracy vs Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "training_plot.png"), dpi=150)
    plt.savefig(os.path.join(args.output_dir, "training_plot.pdf"), bbox_inches="tight")
    plt.close()

    print(f"Saved plot to {os.path.join(args.output_dir, 'training_plot.png')}")
    print(f"Saved plot to {os.path.join(args.output_dir, 'training_plot.pdf')}")


if __name__ == "__main__":
    main()
