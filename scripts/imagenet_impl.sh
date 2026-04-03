#!/bin/bash

source .venv/bin/activate

nohup python scripts/imagenet_impl.py \
    --epochs 300 \
    --train_ratio 0.002 \
    --val_ratio 0.002 \
    --batch_size 128 \
    --output_dir outputs \
    > imagenet_train.log 2>&1 &
