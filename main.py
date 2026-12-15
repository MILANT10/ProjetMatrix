from matplotlib import pyplot as plt
import numpy as np
import cv2 as cv

cap = cv.VideoCapture(0)
 
# Check if the webcam was opened successfully
if not cap.isOpened():
    print("Error: Could not access the webcam.")
else:
    print("Webcam accessed successfully!")
 
while cap.isOpened():
    ret, frame = cap.read()
 
    if ret:
        # Display the frame using imshow
        cv.imshow("Captured Frame", frame)
        if cv.waitKey(1) == ord('q'):
            break 
    else:
        print("Error: Could not capture a frame.")
 
# Release the webcam
cap.release()
cv.destroyAllWindows()