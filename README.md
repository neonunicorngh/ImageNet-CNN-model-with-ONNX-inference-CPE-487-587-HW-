# ImageNet CNN Homework

## Project Structure

- `deepl/multiclass.py`
  - `ConvLayer`
  - `ImageNetCNN`
  - `CNNTrainer`
- `scripts/imagenet_impl.py`
  - training script
- `scripts/imagenet_impl.sh`
  - background execution script
- `scripts/imagenet_inference.py`
  - ONNX inference script
- `outputs/`
  - saved example images
  - saved model files
  - saved training plots

## Dataset

The ImageNet dataset is loaded from the local Arrow cache on Lovelace:

```bash
/data/CPE_487-587/imagenet-1k-arrow
