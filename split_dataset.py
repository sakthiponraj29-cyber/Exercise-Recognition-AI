import os
import shutil
import random

SOURCE = "dataset"
DEST = "data"

CLASSES = ["BenchPress", "BodyWeightSquats", "Lunges", "PushUps", "JumpRope"]

for cls in CLASSES:
    src_path = os.path.join(SOURCE, cls)
    train_path = os.path.join(DEST, "train", cls)
    val_path = os.path.join(DEST, "val", cls)

    os.makedirs(train_path, exist_ok=True)
    os.makedirs(val_path, exist_ok=True)

    videos = os.listdir(src_path)
    random.shuffle(videos)

    train_size = int(0.8 * len(videos))
    train_videos = videos[:train_size]
    val_videos = videos[train_size:]

    for v in train_videos:
        shutil.copy(os.path.join(src_path, v), os.path.join(train_path, v))

    for v in val_videos:
        shutil.copy(os.path.join(src_path, v), os.path.join(val_path, v))

print("Dataset split completed!")
