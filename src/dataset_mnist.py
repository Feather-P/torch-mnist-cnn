import io
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


class MnistDataset(Dataset[Tuple[Tensor, str]]):
    def __init__(
        self,
        parquet_path: Path,
        transform: Optional[Callable[[Image.Image], Tensor]] = None,
    ) -> None:
        self.parquet_file = pq.ParquetFile(parquet_path)
        self.num_rows = self.parquet_file.metadata.num_rows
        origin_labels = self.parquet_file.read(columns=["label"])  # type: ignore
        self.labels: List[str] = origin_labels["label"].to_pylist()  # type: ignore
        origin_images = self.parquet_file.read(columns=["image"])  # type: ignore
        raw_image_list = origin_images["image"].to_pylist()
        self.images_data: List[bytes] = [item["bytes"] for item in raw_image_list]  # type: ignore
        self.transform = transform

    def __len__(self) -> int:
        return self.num_rows

    def __getitem__(self, index: int) -> Tuple[Tensor, str]:
        label = self.labels[index]
        img_data = self.images_data[index]
        image = Image.open(io.BytesIO(img_data))
        if self.transform:
            image = self.transform(image)
        else:
            img_array = np.array(image, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            image = torch.from_numpy(img_array)  # type: ignore

        return image, label
