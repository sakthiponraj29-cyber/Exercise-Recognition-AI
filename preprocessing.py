import cv2
import os

VIDEO_DIR = "data"
OUTPUT_DIR = "frames"
FRAME_COUNT = 30  # take 30 frames from every video

def extract_frames(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        return

    step = max(total_frames // FRAME_COUNT, 1)
    frame_id = 0
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % step == 0 and count < FRAME_COUNT:
            img_path = os.path.join(output_folder, f"{count}.jpg")
            cv2.imwrite(img_path, frame)
            count += 1

        frame_id += 1

    cap.release()


CLASSES = ["BenchPress", "BodyWeightSquats", "Lunges", "PushUps", "JumpRope"]

for split in ["train", "val"]:
    for cls in CLASSES:
        input_folder = os.path.join(VIDEO_DIR, split, cls)
        output_class_folder = os.path.join(OUTPUT_DIR, split, cls)

        os.makedirs(output_class_folder, exist_ok=True)

        for video in os.listdir(input_folder):
            video_path = os.path.join(input_folder, video)

            video_name = os.path.splitext(video)[0]
            output_folder = os.path.join(output_class_folder, video_name)

            print(f"Processing {video_path} -> {output_folder}")
            extract_frames(video_path, output_folder)

print("Frame extraction completed!")
