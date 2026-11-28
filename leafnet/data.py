"""Beans leaf-disease dataset (Makerere AI Lab) + image transforms."""
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet stats (pretrained backbone)

train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
    T.ColorJitter(0.3, 0.3, 0.3, 0.05),
    T.ToTensor(), T.Normalize(MEAN, STD),
])
eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


class Beans(Dataset):
    """Wraps a Hugging Face split so it works with multi-process DataLoaders on Windows."""

    def __init__(self, split, tf):
        self.split, self.tf = split, tf

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        row = self.split[i]
        return self.tf(row["image"].convert("RGB")), row["labels"]


def get_splits():
    ds = load_dataset("AI-Lab-Makerere/beans")
    return ds["train"], ds["validation"], ds["test"]


def loaders(batch_size=32, workers=0):
    # workers=0 loads images in the main process: the dataset is small (~1k images) and each
    # worker process on Windows re-imports torch, which needs a lot of RAM.
    train, val, test = get_splits()
    mk = lambda split, tf, shuffle: DataLoader(Beans(split, tf), batch_size=batch_size, shuffle=shuffle,
                                               num_workers=workers, persistent_workers=workers > 0,
                                               pin_memory=True)
    return mk(train, train_tf, True), mk(val, eval_tf, False), mk(test, eval_tf, False)
