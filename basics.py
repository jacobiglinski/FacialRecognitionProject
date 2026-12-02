import cv2
import numpy as np
import face_recognition

imgRob1 = face_recognition.load_image_file('ImagesBasic/robertlewandowski1.jpg')
imgRob1 = cv2.cvtColor(imgRob1, cv2.COLOR_BGR2RGB)
scale = 600 / imgRob1.shape[0]  # shape[0] is the height in pixels
imgRob1 = cv2.resize(imgRob1, None, fx=scale, fy=scale)

imgRob2 = face_recognition.load_image_file('ImagesBasic/robertlewandowski2.jpg')
imgRob2 = cv2.cvtColor(imgRob2, cv2.COLOR_BGR2RGB)

cv2.imshow('Robert Lewandowski 1', imgRob1)
cv2.imshow('Robert Lewandowski 2', imgRob2)
cv2.waitKey(0)