
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# Dataset location
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "plantvillage"
    / "PlantVillage-Dataset-master"
    / "raw"
    / "color"
)

# Training configuration
IMAGE_SIZE = 224
BATCH_SIZE = 8
RANDOM_STATE = 42


def get_transforms():
    """Define transformations for training and evaluation."""

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, evaluation_transform


def create_dataloaders(
    batch_size=BATCH_SIZE,
    num_workers=0
):
    """Create stratified training, validation and testing loaders."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_PATH}"
        )

    train_transform, eval_transform = get_transforms()

    # Load dataset metadata without loading all images into RAM.
    base_dataset = datasets.ImageFolder(DATASET_PATH)

    targets = base_dataset.targets
    indices = list(range(len(targets)))

    # 70% training, 30% temporary data.
    train_indices, temp_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=targets
    )

    # Divide temporary data equally:
    # 15% validation and 15% testing.
    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=[targets[i] for i in temp_indices]
    )

    # Separate dataset objects allow different transformations.
    train_dataset = datasets.ImageFolder(
        DATASET_PATH,
        transform=train_transform
    )

    eval_dataset = datasets.ImageFolder(
        DATASET_PATH,
        transform=eval_transform
    )

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(eval_dataset, val_indices)
    test_subset = Subset(eval_dataset, test_indices)

    # Calculate class weights using training samples only.
    train_labels = torch.tensor(
        [targets[i] for i in train_indices],
        dtype=torch.long
    )

    class_counts = torch.bincount(
        train_labels,
        minlength=len(base_dataset.classes)
    )

    class_weights = (
        len(train_labels)
        / (len(base_dataset.classes) * class_counts.float())
    )

    # Create DataLoaders.
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_weights,
        base_dataset.classes
    )
