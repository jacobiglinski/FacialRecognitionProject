import cv2
import numpy as np
import face_recognition
import os
import queue
import multiprocessing as mp


def findEncodings(images, names):
    encodeList = []
    foundNames = []
    for img, name in zip(images, names):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # cv2.imread loads BGR; face_recognition wants RGB
        encodes = face_recognition.face_encodings(img)
        if not encodes:
            # Try again with the image shrunk to half size
            smallImg = cv2.resize(img, None, fx=0.5, fy=0.5)
            encodes = face_recognition.face_encodings(smallImg)
            if encodes:
                print(f'Found face in {name} after resizing')
        if not encodes:
            print(f'No face found in {name}, skipping it')
            continue
        encodeList.append(encodes[0])
        foundNames.append(name)
    return encodeList, foundNames


def recognizeWorker(frameQueue, resultQueue, encodeListKnown, names):
    """Runs in a separate process: works out WHO is in each frame it's given (slow, ~0.5s)."""
    while True:
        imgS = frameQueue.get()

        facesCurFrame = face_recognition.face_locations(imgS)
        encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

        results = []
        for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
            #print(faceDis)
            matchIndex = np.argmin(faceDis)

            if matches[matchIndex]:
                name = names[matchIndex].upper()
                #print(name)
                results.append((name, faceLoc))
        resultQueue.put(results)


def nameForFace(faceLoc, namedFaces):
    """Find the name of the recognized face closest to this box (or None if none is close)."""
    top, right, bottom, left = faceLoc
    cx, cy = (left + right) / 2, (top + bottom) / 2
    bestName, bestDist = None, (right - left)  # must be within about one face-width
    for name, (t, r, b, l) in namedFaces:
        dist = np.hypot((l + r) / 2 - cx, (t + b) / 2 - cy)
        if dist < bestDist:
            bestName, bestDist = name, dist
    return bestName


if __name__ == '__main__':
    path = 'ImagesBasic'
    images = []
    names = []
    myList = os.listdir(path)
    print(myList)
    for cl in myList:
        curImg = cv2.imread(f'{path}/{cl}')
        images.append(curImg)
        names.append(os.path.splitext(cl)[0])
    print(names)

    encodeListKnown, names = findEncodings(images, names)
    print("Encoding complete")

    # Start the slow recognition in its own process so the video never waits for it
    frameQueue = mp.Queue(maxsize=1)
    resultQueue = mp.Queue()
    worker = mp.Process(target=recognizeWorker, args=(frameQueue, resultQueue, encodeListKnown, names), daemon=True)
    worker.start()

    cap = cv2.VideoCapture(0)
    namedFaces = []  # (name, faceLoc) from the worker's most recent answer

    while True:
        success, img = cap.read()
        if not success:
            break
        imgS = cv2.resize(img, (0,0), None, 0.25, 0.25)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        # Finding WHERE faces are is fast, so do it every frame to keep the box on your face
        facesCurFrame = face_recognition.face_locations(imgS)

        # Hand a frame to the worker if it's ready for another one
        try:
            frameQueue.put_nowait(imgS)
        except queue.Full:
            pass

        # Pick up the worker's newest names, if it has finished one
        try:
            while True:
                namedFaces = resultQueue.get_nowait()
        except queue.Empty:
            pass

        for faceLoc in facesCurFrame:
            name = nameForFace(faceLoc, namedFaces)
            if name is None:
                continue
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4
            cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,0), 2)
            cv2.rectangle(img, (x1,y2-35), (x2,y2), (255,0,0), cv2.FILLED)
            cv2.putText(img, name, (x1+6,y2-6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Webcam', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # press q to quit
            break

    # Stop the worker; cancel_join_thread stops Python waiting to deliver leftover frames to it
    frameQueue.cancel_join_thread()
    worker.terminate()
    cap.release()
    cv2.destroyAllWindows()
