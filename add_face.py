import sys
import cv2
import face_recognition
from faces_db import init_db, add_face

def add_from_image(name, img_path):
    image = face_recognition.load_image_file(img_path)
    encodings = face_recognition.face_encodings(image)
    if not encodings:
        print("No face found in image!")
        return
    add_face(name,encodings[0])
    print(f"Enrolled {name} from {img_path}")
    

def add_from_webcam(name):
    video = cv2.VideoCapture(0)
    print(("Press SPACE to capture, 'q' to cancel."))
    while True:
        ret, frame = video.read()
        if not ret:
            break
        cv2.imshow("ADD - Press SPACE to capture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            rgb = frame[: ,: , ::-1]
            encodings = face_recognition.face_encodings(rgb)
            if encodings:
                add_face(name, encodings[0])
                print(f"ADDED {name} from webcam")
            else:
                print("No face detected, try again")
                break
        elif key == ord('q'):
            break
    
    video.release()
    cv2.destroyAllWindows()    
    
if __name__ == "__main__":
    init_db()
    if len(sys.argv) < 3:
        print("Usage: python enroll_face.py <name> <image_path | --webcam>")       
        sys.exit(1)
    
    name = sys.argv[1]
    source = sys.argv[2]
    
    if source == "--webcam":
        add_from_webcam(name)
    else:
        add_from_image(name, source)