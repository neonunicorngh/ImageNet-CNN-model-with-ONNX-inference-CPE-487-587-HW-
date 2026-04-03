import argparse
import numpy as np
from PIL import Image

import onnxruntime as ort
from torchvision import transforms
from datasets import load_from_disk


def parse_args():
    parser = argparse.ArgumentParser(description="ImageNet ONNX inference")
    parser.add_argument("--model", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    return parser.parse_args()


def main():
    args = parse_args()

    dataset = load_from_disk("/data/CPE_487-587/imagenet-1k-arrow")
    train_dataset = dataset["train"]
    class_names = train_dataset.features["label"].names

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    image = Image.open(args.image).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)
    image_array = image_tensor.numpy().astype(np.float32)

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    outputs = session.run(None, {input_name: image_array})
    logits = outputs[0]
    pred_id = int(np.argmax(logits, axis=1)[0])

    full_label = class_names[pred_id]
    primary_name = full_label.split(",")[0].strip()

    print(f"Predicted class ID: {pred_id}")
    print(f"Primary class name: {primary_name}")
    print(f"Full label: {full_label}")


if __name__ == "__main__":
    main()
