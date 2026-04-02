from pathlib import Path

import numpy as np
import PIL
import PIL.Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_mnist import MnistDataset
from model import SimpleNetwork

BATCH_SIZE = 128
LEARNING_RATE = 5e-4
LEARNING_MIN = 1e-9
NUM_EPOCHS = 10
TQDM_COLS = 120
TRAIN_PARQUET_PATH = Path("./dataset/mnist/mnist/train-00000-of-00001.parquet")
TEST_PARQUET_PATH = Path("./dataset/mnist/mnist/test-00000-of-00001.parquet")
DEVICE = "auto"

CHECKPOINT_PATH = Path("./outputs/models")


# 数据集准备
def transform(img: PIL.Image.Image) -> torch.Tensor:
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return torch.from_numpy(img_array)  # type: ignore


train_dataset = MnistDataset(parquet_path=TRAIN_PARQUET_PATH, transform=transform)
test_dataset = MnistDataset(parquet_path=TEST_PARQUET_PATH, transform=transform)

# 数据加载器准备
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# 选择运行设备
def get_device_if(device_str: str = "auto") -> torch.device:
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


device = get_device_if(DEVICE)
print(f"Using device: {device}")

# 初始化模型
print("Initialzing network")
model = SimpleNetwork().to(device)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=NUM_EPOCHS - 2, eta_min=LEARNING_MIN
)

for epoch in range(NUM_EPOCHS):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    train_loader_tqdm = tqdm(
        train_loader, desc=f"Epoch [{epoch + 1}/{NUM_EPOCHS}] Train", ncols=TQDM_COLS
    )

    current_lr = optimizer.param_groups[0]["lr"]

    for batch_idx, (images, labels) in enumerate(train_loader_tqdm):
        # 将数据移动到运行设备
        images = images.to(device)
        labels = labels.to(device)

        # 清零梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()  # type: ignore

        # 统计训练信息
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()

        avg_loss_so_far = train_loss / (batch_idx + 1)
        acc_so_far = 100.0 * train_correct / train_total
        train_loader_tqdm.set_postfix(  # type: ignore
            loss=f"{avg_loss_so_far:.4f}",
            acc=f"{acc_so_far:.1f}%",
            lr=f"{current_lr:.2e}",
        )

    # 更新学习率，指数衰减
    scheduler.step()

    # 模型评估
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():  # 禁用梯度计算
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)

            # 计算损失
            loss = criterion(outputs, labels)

            # 统计测试信息
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] | "
            f"Train Loss: {train_loss / len(train_loader):.4f}, "
            f"Train Acc: {100.0 * train_correct / train_total:.2f}% | "
            f"Test Acc: {100.0 * test_correct / test_total:.2f}%"
        )

        checkpoint: dict[str, object] = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }

        print("Saving model")
        torch.save(checkpoint, CHECKPOINT_PATH / "last_checkpoint.pth")
