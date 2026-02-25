# Adapted from https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/gesture_recognizer/python/gesture_recognizer.ipynb
# Copyright 2023 The MediaPipe Authors

import cv2 
import mediapipe as mp
import numpy as np
import os 
import wget

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import draw_gesture_on_image

model_file = 'models/gesture_recognizer.task'

# Download the model, if not already downloaded
if not os.path.isfile(model_file):
    os.makedirs('models/', exist_ok=True)
    wget.download('https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task', out='models/')

# Create GestureRecognizer object.
base_options = python.BaseOptions(model_asset_path=model_file)
options = vision.GestureRecognizerOptions(base_options=base_options, 
                                          running_mode=vision.RunningMode.VIDEO)
recognizer = vision.GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(-1)
frametime = int(1000/cap.get(cv2.CAP_PROP_FPS))
timestamp = 0
frame_count = 0

while cv2.waitKey(1) < 0:    
    ret, frame = cap.read()
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    
    gesture_result = recognizer.recognize_for_video(image,timestamp)
    
    # You could add additional processing based on the model output HERE:
    #
    #
    # ------------------------------------------------------------------
    
    # Print gesture and handedness periodically
    if frame_count % 60 == 0:
        print(gesture_result.gestures, gesture_result.handedness)
    
    image_copy = np.copy(image.numpy_view())
    out_image = draw_gesture_on_image(image_copy, gesture_result)
    
    cv2.imshow('hand_gestures', out_image)
    timestamp+=frametime
    frame_count+=1
    
cap.release()
cv2.destroyAllWindows()