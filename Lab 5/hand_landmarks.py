# Adapted from https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/hand_landmarker/python/hand_landmarker.ipynb
# Copyright 2023 The MediaPipe Authors

import cv2 
import mediapipe as mp
import numpy as np 
import os
import wget

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import draw_hand_landmarks_on_image

model_file = 'models/hand_landmarker.task'

# Download the model, if not already downloaded
if not os.path.isfile(model_file):
    os.makedirs('models/', exist_ok=True)    
    wget.download('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', out='models/')

# Create GestureRecognizer object.
base_options = python.BaseOptions(model_asset_path=model_file)
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       running_mode=vision.RunningMode.VIDEO,
                                       num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(-1)
frametime = int(1000/cap.get(cv2.CAP_PROP_FPS))
timestamp = 0
frame_count = 0

while cv2.waitKey(1) < 0:    
    ret, frame = cap.read()
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    
    detection_result = detector.detect_for_video(image,timestamp)
    
    # You could add additional processing based on the model output HERE:
    #
    #
    # ------------------------------------------------------------------
    
    # Print handedness and landmarks periodically
    if frame_count % 60 == 0:
        print(detection_result.handedness, detection_result.hand_landmarks)
        
    image_copy = np.copy(image.numpy_view())
    out_image = draw_hand_landmarks_on_image(image_copy, detection_result)

    cv2.imshow('hand_landmarks', out_image)
    timestamp+=frametime
    frame_count+=1
    
cap.release()
cv2.destroyAllWindows()