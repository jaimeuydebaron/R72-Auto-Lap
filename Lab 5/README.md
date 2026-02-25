# COSC428 Lab 5 - Mediapipe

## Objectives
This lab introduces the **Google MediaPipe Vision API**.

You will use MediaPipe **to detect faces and face landmarks, hand landmarks, and hand gestures**.

You will need to read and run some small applications written in Python. From this lab, you should gain an understanding of how a modern machine learning API (MediaPipe) could be integrated into a larger computer vision project pipeline.

## Lab content

- [Activate Python environment](#activate-python-environment)
- [Lab preparation](#preparation)
- [Troubleshooting](#troubleshooting)
- [Face detection](#face-detection)

### Activate Python Environment
Activate the virtual environment for the computer vision labs.

If you are running these scripts from a terminal, you can use the command below.

`source /csse/misc/course/cosc428/environments/env_2025/bin/activate`

If you would like to run from your IDE of choice, the python interpreter for this environment can be found here.

`/csse/misc/course/cosc428/environments/env_2025/bin/python3.12`

## Preparation
This lab can be downloaded from our gitlab repo, and we recommend cloning to the `/local` directory of your computer as the space on your network drive is limited. To avoid potential `File exists` errors when cloning, we create a folder using your student usercode (e.g. abc123).

`cd /local`

`mkdir -p $USER && cd $USER`

`git clone https://eng-git.canterbury.ac.nz/owb14/cosc428-lab5`

## Troubleshooting
- If you get a video I/O error, change the “0” in VideoCapture to “-1” which grabs the first available camera.
- If you still cannot access the camera at any time, try unplugging it and plugging it back in.
- You can check your camera exists on Linux with: `ls /dev/video*` in the bash terminal.
- If you get error `QObject::moveToThread: Current thread is not the object's thread. Cannot move to target thread` on a Lab 3 PC, then you probably accidentally installed OpenCV. (To fix, run `pip3 uninstall opencv-python` (or `pip uninstall opencv-python`))

## Face detection
In lab 1 you experimented with face detection using a Haar Cascade classifier, and tested the limitations of the algorithm given different facial orientations. 

Hopefully you found that the classifier struggled when presented with faces at angles, even if most of the face was still visible. Although we could apply another classifier for those cases, deep learning-based approaches such as the MediaPipe Face detector provide an effective and accurate alternative.

This example uses the [BlazeFace](https://arxiv.org/abs/1907.05047) architecture to perform robust real-time face detection. 

### To do:
- Run `face_detection.py`
- Rotate your head sideways and forward/backwards to see the limitations of this approach.
- Face bounding box and keypoint locations should be printed in the terminal.
    - Is this information useful?


## Face landmark detection
As an extension to face detection, face landmark detection finds keypoints for each detected face, and enables us to identify facial features and expressions. 

This example uses the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python), a pipeline that first detects faces using BlazeFace, then produces a complete face mesh with [FaceMesh](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf), and finally outputs a score representing potential facial expressions using [Blendshape](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf).

### To do:
- Run `face_landmarks.py`
- The face blendshapes scores should be printed in the terminal. 
    - How could these scores be used as part of a larger computer vision project?

## Hand landmark detection
Hand landmark detection allows us to detect and track hand keypoints, producing a skeleton-like output for each detected hand. 

### To do:
- Run `hand_landmarks.py`
- How could we use this output to detect human-object interaction?

## Hand gesture recognition
Extending hand landmark detection above, hand gesture detection allows us to detect typical hand gestures such as a closed fist or thumbs up/down.

### To do:
- Run `hand_gestures.py`


