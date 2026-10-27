import os
import subprocess
import cv2
import face_recognition
import numpy as np
from faces_db import *


TOL = 0.5
PROB_THRESH = 0.6
FRAME_SCALE = 0.25
CLASSIFIER_PATH = "classifier.pkl"

def load_classifier():
    if os.path.exists(CLASSIFIER_PATH):
        import joblib
        return joblib.load(CLASSIFIER_PATH)
    return None

def identify(face_encoding, classifier, known_encodings, known_names):
    if classifier is not None:
        probs = classifier.predict_proba([face_encoding])[0]
        best_idx = int(np.argmax(probs))
        confidence = probs[best_idx]
        if confidence >= PROB_THRESH:
            return f"{classifier.classess_[best_idx]} ({confidence:.0%})"
        return "Unknown"
    
    if known_encodings:
        distances = face_recognition.face_distance(known_encodings,face_encoding)
        best_idx = int(np.argmin(distances))
        if distances[best_idx] <= TOL:
            return known_names[best_idx]
    
    return "Unknown"

def add_current_frame(frame, known_encodings,known_names):
    rgb_frame = frame[:, :, ::-1]
    locations = face_recognition.face_locations(rgb_frame)
    encodings = face_recognition.face_encodings(rgb_frame, locations)
    
    if not encodings:
        print("No face detected")
        return
    
    if len(encodings) > 1:
        areas = [(bottom - top) * (right - left) for (top,right,bottom,left) in locations]
        idx = int(np.argmax(areas))
        encoding = encodings[idx]
        print("Multiple faces detected")
    else:
        encoding = encodings[0]
        
    name = input("Enter a name for this face: ").strip()
    if not name:
        print("No name entered, cancelling enrollment")
        return
    
    add_face(name, encoding)
    known_encodings.append(encoding)
    known_names.append(name)
    print(f"Enrolled {name} Press 't' to retrain the classifier so it includes this")
    
def retrain_classifier():
    print("Training classifier...")
    result = subprocess.run(["python", "train_classifier.py"], capture_output=True,text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)

def main():
    init_db()
    known_encodings, known_names = load_faces()
    classifier = load_classifier()
    print(f"Loaded {len(known_names)} face(s) from database: {known_names}")
    print(f"Classifier {'loaded' if classifier else 'not found - using distance matching'}")
    print("Press 'n' to enroll a face, 't' to (re)train the classifier, 'q' to quit.")
 
    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("Could not open webcam.")
        return
    while True:
        ret, frame = video.read()
        if not ret:
            break
 
        small_frame = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        rgb_small_frame = small_frame[:, :, ::-1]
 
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
 
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            name = identify(face_encoding, classifier, known_encodings, known_names)
 
            scale = int(1 / FRAME_SCALE)
            top, right, bottom, left = top * scale, right * scale, bottom * scale, left * scale
 
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 10),cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
 
        cv2.putText(frame, "'n'=enroll  't'=train  'q'=quit",(10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Facial Recognition", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            add_current_frame(frame, known_encodings, known_names)
        elif key == ord('t'):
            retrain_classifier()
            classifier = load_classifier() 
    
    video.release()
    cv2.destroyAllWindows()
    
if __name__=="__main__":
    main()