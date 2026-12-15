from matplotlib import pyplot as plt
import numpy as np
import cv2 as cv

face_cascade = cv.CascadeClassifier('./haarcascade_frontalface_alt.xml')
eye_cascade = cv.CascadeClassifier("./haarcascade_eye_tree_eyeglasses.xml")


def height_bit(frame, pixel_size):
    h,w = frame.shape[:2]

    temp = cv.resize(frame, (w // pixel_size, h//pixel_size), interpolation=cv.INTER_LINEAR)
    pixelated = cv.resize(temp, (w,h), interpolation=cv.INTER_NEAREST)

    return pixelated

# Création d'une fenêtre nommée Matrix avec une taille moyenne
cv.namedWindow("Matrix", cv.WINDOW_NORMAL)
cv.resizeWindow("Matrix", 1200, 800)

# Lecture de la webcam
cap = cv.VideoCapture(0)
 
# Vérification que la webcam est ouverte
if not cap.isOpened():
    print("Error: Could not access the webcam.")
else:
    print("Webcam accessed successfully!")

# Alpha et image des lunettes
neo_sunglass_alpha = cv.imread("./img/neo_sunglasses_fond.jpg").astype(np.float32) / 255.0
sunglass = cv.imread("./img/neo_sunglasses_only.png").astype(np.float32)
 
# Lecture des frames 
while cap.isOpened():
    ret, frame = cap.read()

    # Passage de la frame en niveau de gris
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Détection des visages
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    for (x, y, w, h) in faces:
        # cv.ellipse(frame, (x + int(w * 0.5), y + int(h * 0.5)), (int(w * 0.5), int(h * 0.5)), 0, 0, 360, (255, 0, 255), 4)

        # Déclaration d'une ROI en niveau de gris et en couleur pour ajouter les lunettes
        roi_gray = gray[y:y + h, x:x + w]

        # Détection des yeux
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)
        if len(eyes) > 0:
            # Zone des yeux : ~80% de la largeur du visage, placée au premier tiers supérieur
            gx = x + int(w * 0.1)
            gy = y + int(h * 0.25)
            gw = int(w * 0.8)
            gh = int(h * 0.3)

            # Resize des lunette et de l'alpha
            sunglass_resized = cv.resize(sunglass, (gw, gh))
            alpha_resized = cv.resize(neo_sunglass_alpha, (gw, gh))
        
            roi_color = frame[gy:gy + gh, gx:gx + gw].astype(np.float32)
            premier_plan_masque = cv.multiply(alpha_resized, sunglass_resized)
            fond_masque = cv.multiply(1.0 - alpha_resized, roi_color)

            # Ajout du masque
            frame[gy:gy + gh, gx:gx + gw] = cv.add(premier_plan_masque, fond_masque).astype(np.uint8)
        
    if ret:
        # Affichage de la frame
        cv.imshow("Matrix", frame)
        if cv.waitKey(1) == ord('q'):
            break 
    else:
        print("Error: Could not capture a frame.")
 
# Libération mémoire et suppression des fenêtres
cap.release()
cv.destroyAllWindows()