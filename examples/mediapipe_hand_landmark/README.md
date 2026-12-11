# MediaPipe Hand Landmark

`mediapipe_hand_landmark/` is the MediaPipe Hand Landmark (full) model compiled for the
RZ/V2H DRP-AI accelerator with RUHMI MPU DRP-AI3 v3.0.0 (DRP-AI Translator i8). The model
takes a cropped hand image and predicts 21 hand keypoints (`keypoint_2d`).

The `preprocess/` folder holds the DRP-AI hardware preprocessing objects of the build.
DRP-AI Deployment preprocesses on the CPU and does not use them.

The original model is from [MediaPipe](https://github.com/google-ai-edge/mediapipe) and is
distributed under the Apache License 2.0. See [`LICENSE`](LICENSE).
