import cv2
import numpy as np
import face_recognition

imgRob1 = face_recognition.load_image_file('ImagesBasic/robertlewandowski1.jpg')
scale = 600 / imgRob1.shape[0]  # shape[0] is the height in pixels
imgRob1 = cv2.resize(imgRob1, None, fx=scale, fy=scale)

imgRob2 = face_recognition.load_image_file('ImagesBasic/robertlewandowski2.jpg')

faceLoc = face_recognition.face_locations(imgRob1)[0]
encodeRob = face_recognition.face_encodings(imgRob1)[0]
cv2.rectangle(imgRob1, (faceLoc[3], faceLoc[0]), (faceLoc[1], faceLoc[2]), (255,0,255), 2)

faceLoc2 = face_recognition.face_locations(imgRob2)[0]
encodeRob2 = face_recognition.face_encodings(imgRob2)[0]
cv2.rectangle(imgRob2, (faceLoc2[3], faceLoc2[0]), (faceLoc2[1], faceLoc2[2]), (255,0,255), 2)

results = face_recognition.compare_faces([encodeRob], encodeRob2)
faceDis = face_recognition.face_distance([encodeRob], encodeRob2)
print(results, faceDis)
cv2.putText(imgRob2, f'{results[0]} {round(faceDis[0], 2)}', (50,50), cv2.FONT_HERSHEY_COMPLEX, 1, (255,0,0), 2)



# face_recognition uses RGB, but OpenCV displays BGR, so convert just for showing
imgRob1 = cv2.cvtColor(imgRob1, cv2.COLOR_RGB2BGR)
imgRob2 = cv2.cvtColor(imgRob2, cv2.COLOR_RGB2BGR)
cv2.imshow('Robert Lewandowski 1', imgRob1)
cv2.imshow('Robert Lewandowski 2', imgRob2)
cv2.waitKey(0)