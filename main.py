import numpy as np
import cv2 as cv
import string
import random

# Chargement des classifieurs Haar
face_cascade = cv.CascadeClassifier('./haarcascade_frontalface_alt.xml')
eye_cascade = cv.CascadeClassifier("./haarcascade_eye_tree_eyeglasses.xml")

# Couleurs (format BGR dans OpenCV)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
BLACK = (0, 0, 0)

# Dimensions de la fenêtre
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800

# Dictionnaire centralisant l'état des filtres et les zones cliquables
ui_state = {
    "sunglass": False,
    "hat": False,
    "matrix": False,
    "bits": False,
    "buttons": {}  # SCoordoonées de chaque bouton
}

# Liste des boutons
MENU_ITEMS = [
    ("sunglass", "Lunette"),
    ("hat", "Chapeau"),
    ("matrix", "Matrix"),
    ("bits", "8-Bits")
]

# Image des lunettes (normal et alpha)
neo_sunglass_alpha = cv.imread("./img/neo_sunglasses_fond.jpg").astype(np.float32) / 255.0
sunglass = cv.imread("./img/neo_sunglasses_only.png").astype(np.float32)

# Image du chapeau (normal et alpha)
choixpo_alpha = cv.imread("./img/choixpo_fond.jpg").astype(np.float32) / 255.0
choixpo = cv.imread("./img/choixpo_only.png").astype(np.float32)

# Permet de créer l'image en 8 bits
def height_bit(frame, pixel_size=8):
    # Passe l'image en effet pixelisé (8-bits).
    h, w = frame.shape[:2]
    temp = cv.resize(frame, (w // pixel_size, h // pixel_size), interpolation=cv.INTER_LINEAR)
    return cv.resize(temp, (w, h), interpolation=cv.INTER_NEAREST)  

# Permet d'afficher le chapeau
def display_chapeau(faces):
    for (x, y, w, h) in faces:
        gw = int(w * 1.2)
        ratio = choixpo.shape[0] / choixpo.shape[1]
        gh = int(gw * ratio)
        gx = x - int((gw - w) / 2)
        gy = y - int(gh * 0.8) 
        
        if gy >= 0 and gx >= 0 and gy + gh <= frame.shape[0] and gx + gw <= frame.shape[1]:
            choixpo_resized = cv.resize(choixpo, (gw, gh))
            alpha_resized = cv.resize(choixpo_alpha, (gw, gh))
            
            roi_color = frame[gy:gy + gh, gx:gx + gw].astype(np.float32)
            premier_plan_masque = cv.multiply(alpha_resized, choixpo_resized)
            fond_masque = cv.multiply(1.0 - alpha_resized, roi_color)
            
            frame[gy:gy + gh, gx:gx + gw] = cv.add(premier_plan_masque, fond_masque).astype(np.uint8)


class Lettre:
    def __init__(self, car, pos, speed, size ,color=(0, 255, 65)):
        self.car = car
        self.x = pos[0]
        self.y = pos[1]
        self.speed = random.randint(2, speed)
        self.color = color
        self.size = size

    def update(self):
        self.y += self.speed
        if self.y >= WINDOW_HEIGHT: 
            self.y = 0

lettre_list = []
# lettre_list.append(Lettre("l", (30,30), 5))

nb_lettre = 200
for i in range(nb_lettre):
    lettre_list.append(Lettre(random.choice(string.ascii_letters), (random.randint(0, WINDOW_WIDTH), random.randint(0, WINDOW_HEIGHT)), 6, random.uniform(0.2, 1.2))) # https://stackoverflow.com/questions/2823316/generate-a-random-letter-in-python

def matrix_rain(frame,size=0.5):

    for l in lettre_list:
        l.update()
        coordinate = (l.x, l.y)
        frame = cv.putText(frame, l.car, coordinate, cv.FONT_HERSHEY_SIMPLEX, size, l.color, 2)

    return frame

# Permet d'afficher les lunettes
def display_sunglass(faces, gray):
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)

        if len(eyes) > 0:
            # Zone des yeux : ~80% de la largeur du visage, placée au premier tiers supérieur
            gx = x + int(w * 0.1)
            gy = y + int(h * 0.25)
            gw = int(w * 0.8)
            gh = int(h * 0.3)

            # Sécurité pour éviter de sortir des bords de l'image
            if gy + gh <= frame.shape[0] and gx + gw <= frame.shape[1]:
                sunglass_resized = cv.resize(sunglass, (gw, gh))
                alpha_resized = cv.resize(neo_sunglass_alpha, (gw, gh))

                roi_color = frame[gy:gy + gh, gx:gx + gw].astype(np.float32)
                premier_plan_masque = cv.multiply(alpha_resized, sunglass_resized)
                fond_masque = cv.multiply(1.0 - alpha_resized, roi_color)

                frame[gy:gy + gh, gx:gx + gw] = cv.add(premier_plan_masque, fond_masque).astype(np.uint8)

def display_images(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if ui_state["hat"]:
        display_chapeau(faces)
    
    if ui_state["sunglass"]:
        display_sunglass(faces, gray)

def draw_ui(frame):
    # Paramètre global de l'interface
    texte_menu = "Menu : "
    font = cv.FONT_HERSHEY_SIMPLEX
    scale_menu = 0.9
    scale_btn = 0.55
    thickness = 2

    # Mesure du titre "Menu : "
    (menu_w, menu_h), _ = cv.getTextSize(texte_menu, font, scale_menu, thickness)

    current_x = 15
    baseline_y = frame.shape[0] - 20
    centre_y = baseline_y - (menu_h // 2)

    # Affichage du titre du menu
    cv.putText(frame, texte_menu, (current_x, baseline_y), font, scale_menu, WHITE, thickness)
    current_x += menu_w + 10

    # Paramètres des boutons
    btn_h = 32
    padding_x = 15
    margin_between_btns = 12

    # Dessin automatique de chaque bouton sur la même ligne
    for key, label in MENU_ITEMS:
        (lbl_w, lbl_h), _ = cv.getTextSize(label, font, scale_btn, thickness)
        btn_w = lbl_w + (padding_x * 2)

        btn_x1 = current_x
        btn_y1 = centre_y - (btn_h // 2)
        btn_x2 = btn_x1 + btn_w
        btn_y2 = btn_y1 + btn_h

        # Sauvegarde de la hitbox du bouton pour le clic souris
        ui_state["buttons"][key] = (btn_x1, btn_y1, btn_x2, btn_y2)

        # Couleur verte si actif, blanche sinon
        color = GREEN if ui_state[key] else WHITE
        cv.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), color, -1)

        # Centrage du texte à l'intérieur du bouton
        txt_x = btn_x1 + padding_x
        txt_y = btn_y1 + (btn_h + lbl_h) // 2
        cv.putText(frame, label, (txt_x, txt_y), font, scale_btn, BLACK, thickness)

        # Décalage de X pour le bouton suivant
        current_x = btn_x2 + margin_between_btns


def mouse_click(event, x, y, flags, param):
    # Gère les clics gauche sur les boutons enregistrés dans ui_state.
    if event == cv.EVENT_LBUTTONDOWN:
        for key, (x1, y1, x2, y2) in param["buttons"].items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                param[key] = not param[key]


# Initialisation de la fenêtre et liaison de la souris 
cv.namedWindow("Matrix", cv.WINDOW_NORMAL)
cv.resizeWindow("Matrix", WINDOW_WIDTH, WINDOW_HEIGHT)
cv.setMouseCallback("Matrix", mouse_click, ui_state)

# Ouverture de la webcam
cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit()

# Boucle principale
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not capture a frame.")
        break

    # Incrustation des lunettes ou du chapeau
    if ui_state["hat"] or ui_state["sunglass"]:
        display_images(frame)

    # Filtre 8 bits
    if ui_state["bits"]:
        frame = height_bit(frame, pixel_size=12)

    # Filtre matrix
    if ui_state["matrix"]:
        frame = matrix_rain(frame)
        pass

    # Affichage de l'interface
    draw_ui(frame)

    # Affichage de la frame
    cv.imshow("Matrix", frame)

    # Quitter avec 'q' ou 'Echap'
    key = cv.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

# Nettoyage
cap.release()
cv.destroyAllWindows()