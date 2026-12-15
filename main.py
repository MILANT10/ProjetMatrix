from matplotlib import pyplot as plt
import numpy as np
import cv2 as cv

face_cascade = cv.CascadeClassifier('./haarcascade_frontalface_alt.xml')

# Lecture de la webcam
cap = cv.VideoCapture(0)
 
# Vérification que la webcam est ouverte
if not cap.isOpened():
    print("Error: Could not access the webcam.")
else:
    print("Webcam accessed successfully!")
 
# Lecture des frames 
while cap.isOpened():
    ret, frame = cap.read()

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    print(len(faces))
    for (x, y, w, h) in faces:
        cv.ellipse(frame, (x + int(w * 0.5), y + int(h * 0.5)), (int(w * 0.5), int(h * 0.5)), 0, 0, 360, (255, 0, 255), 4)
 
    if ret:
        # Affichage de la frame
        cv.imshow("Captured Frame", frame)
        if cv.waitKey(1) == ord('q'):
            break 
    else:
        print("Error: Could not capture a frame.")
 
# Libération mémoire et suppression des fenêtres
cap.release()
cv.destroyAllWindows()