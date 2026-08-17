from pathlib import Path
from collections import Counter

# -----------------------------
# Dataset paths
# -----------------------------

dataset_path = Path("dataset/raw/RDD_SPLIT")

train_images = dataset_path / "train/images"
train_labels = dataset_path / "train/labels"

val_images = dataset_path / "val/images"
val_labels = dataset_path / "val/labels"

test_images = dataset_path / "test/images"
test_labels = dataset_path / "test/labels"


# -----------------------------
# Check folders
# -----------------------------

print("Checking dataset folders...\n")

folders = [
    train_images,
    train_labels,
    val_images,
    val_labels,
    test_images,
    test_labels
]

for folder in folders:
    if folder.exists():
        print("FOUND:", folder)
    else:
        print("MISSING:", folder)


# -----------------------------
# Count files
# -----------------------------

def count_files(image_folder, label_folder):

    images = list(image_folder.glob("*.jpg"))
    labels = list(label_folder.glob("*.txt"))

    return len(images), len(labels)


train_image_count, train_label_count = count_files(
    train_images,
    train_labels
)

val_image_count, val_label_count = count_files(
    val_images,
    val_labels
)

test_image_count, test_label_count = count_files(
    test_images,
    test_labels
)


# -----------------------------
# Print counts
# -----------------------------

print("\nDataset counts:")

print("\nTRAIN")
print("Images:", train_image_count)
print("Labels:", train_label_count)

print("\nVALIDATION")
print("Images:", val_image_count)
print("Labels:", val_label_count)

print("\nTEST")
print("Images:", test_image_count)
print("Labels:", test_label_count)


# -----------------------------
# Check classes
# -----------------------------

class_counts = Counter()

for label_file in train_labels.glob("*.txt"):

    with open(label_file, "r") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) >= 5:

                class_id = int(parts[0])

                class_counts[class_id] += 1


print("\nClass distribution:")

for class_id, count in sorted(class_counts.items()):

    print(f"Class {class_id}: {count} objects")


# -----------------------------
# Check invalid bounding boxes
# -----------------------------

invalid_boxes = 0

for label_file in train_labels.glob("*.txt"):

    with open(label_file, "r") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) != 5:
                invalid_boxes += 1
                continue

            class_id, x, y, width, height = map(float, parts)

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 <= width <= 1
                and 0 <= height <= 1
            ):
                invalid_boxes += 1


print("\nInvalid bounding boxes:", invalid_boxes)


# -----------------------------
# Final message
# -----------------------------

print("\nDataset validation complete!")