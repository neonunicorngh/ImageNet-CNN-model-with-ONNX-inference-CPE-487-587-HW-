import os
import torch
import torch.nn as nn


class ConvLayer(nn.Module):
    """
    One CNN block from Figure 1:
    Conv -> BatchNorm -> ReLU -> MaxPool(2x2, stride=2)

    Conv uses:
    - kernel_size = 3
    - stride = 1
    - padding = 1
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.block(x)


class ImageNetCNN(nn.Module):
    """
    Figure 1 architecture:
    Input(3)
    -> Block1: Conv(64), BN, ReLU, MaxPool
    -> Block2: Conv(128), BN, ReLU, MaxPool
    -> Block3: Conv(256), BN, ReLU, MaxPool
    -> Block4: Conv(512), BN, ReLU, MaxPool
    -> Block5: Conv(512), BN, ReLU, MaxPool
    -> AdaptiveAvgPool2d((1,1))
    -> Flatten -> 512 features
    -> FC(1024) + ReLU + Dropout
    -> FC(num_classes)
    """

    def __init__(self, num_classes=1000, dropout=0.5):
        super().__init__()

        self.features = nn.Sequential(
            ConvLayer(3, 64),
            ConvLayer(64, 128),
            ConvLayer(128, 256),
            ConvLayer(256, 512),
            ConvLayer(512, 512)
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_avg_pool(x)
        x = self.classifier(x)
        return x


class CNNTrainer:
    """
    Trainer class for ImageNetCNN.
    Prints every 10th batch:
    - epoch number
    - batch number
    - loss
    - training accuracy

    Also computes validation accuracy each epoch.
    """

    def __init__(
        self,
        model,
        device,
        criterion,
        optimizer,
        scheduler=None
    ):
        self.model = model
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.train_losses = []
        self.train_accuracies = []
        self.val_accuracies = []

    def train(self, train_loader, val_loader, num_epochs, save_dir="."):
        best_val_acc = -1.0
        os.makedirs(save_dir, exist_ok=True)

        for epoch in range(num_epochs):
            self.model.train()

            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for batch_idx, batch in enumerate(train_loader, start=1):
                inputs = batch["pixel_values"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                preds = torch.argmax(outputs, dim=1)
                running_correct += (preds == labels).sum().item()
                running_total += labels.size(0)

                if batch_idx % 10 == 0:
                    batch_acc = (preds == labels).sum().item() / labels.size(0)
                    print(
                        f"Epoch [{epoch + 1}/{num_epochs}] "
                        f"Batch [{batch_idx}/{len(train_loader)}] "
                        f"Loss: {loss.item():.4f} "
                        f"Train Acc: {batch_acc:.4f}"
                    )

            epoch_train_loss = running_loss / running_total
            epoch_train_acc = running_correct / running_total
            epoch_val_acc = self.validate(val_loader)

            self.train_losses.append(epoch_train_loss)
            self.train_accuracies.append(epoch_train_acc)
            self.val_accuracies.append(epoch_val_acc)

            print(
                f"Epoch [{epoch + 1}/{num_epochs}] "
                f"Train Loss: {epoch_train_loss:.4f} "
                f"Train Acc: {epoch_train_acc:.4f} "
                f"Val Acc: {epoch_val_acc:.4f}"
            )

            if self.scheduler is not None:
                self.scheduler.step()

            if epoch_val_acc > best_val_acc:
                best_val_acc = epoch_val_acc
                self.save_model(os.path.join(save_dir, "best_imagenet_cnn.pth"))
                self.export_onnx(
                    os.path.join(save_dir, "best_imagenet_cnn.onnx"),
                    input_shape=(1, 3, 224, 224)
                )

        return {
            "train_losses": self.train_losses,
            "train_accuracies": self.train_accuracies,
            "val_accuracies": self.val_accuracies
        }

    @torch.no_grad()
    def validate(self, val_loader):
        self.model.eval()

        total_correct = 0
        total_samples = 0

        for batch in val_loader:
            inputs = batch["pixel_values"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)

            outputs = self.model(inputs)
            preds = torch.argmax(outputs, dim=1)

            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

        return total_correct / total_samples

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)
        print(f"Saved PyTorch model to: {path}")

    def export_onnx(self, path, input_shape=(1, 3, 224, 224)):
        self.model.eval()
        dummy_input = torch.randn(*input_shape).to(self.device)

        torch.onnx.export(
            self.model,
            dummy_input,
            path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"}
            },
            opset_version=12
        )
        print(f"Saved ONNX model to: {path}")
