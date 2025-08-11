"""
#radhey radhey
import face_recognition
import cv2
import numpy as np
import csv
from datetime import datetime
videorecord= cv2.VideoCapture(0)
anshimage=face_recognition.load_image_file("ansh.jpg")
arushiimage=face_recognition.load_image_file("arushi.jpeg")
donaldimage=face_recognition.load_image_file("donald.jpg")
elonimage=face_recognition.load_image_file("elon.jpg")
anshencoding=face_recognition.face_encodings(anshimage)[0]
arushiencoding=face_recognition.face_encodings(arushiimage)[0]
donaldencoding=face_recognition.face_encodings(donaldimage)[0]
elonencoding=face_recognition.face_encodings(elonimage)[0]
known_encoding=[anshencoding,donaldencoding,arushiencoding,elonencoding]
know_faces=["Ansh","Donald","Arushi","Elon"]
students=know_faces.copy()
now=datetime.now()
current_date=now.strftime("%y-%m-%d")
f=open("{current_date}.csv","w+",newline="")
linewriter=csv.writer(f)
while True:
    ret,frame=videorecord.read()
    fast_frame=cv2.resize(frame,(0,0),fx=0.25,fy=0.25)
    rgbframe=cv2.cvtColor(fast_frame,cv2.COLOR_BGR2RGB)
    facelocation=face_recognition.face_locations(rgbframe)
    frame_face_encoding=face_recognition.face_encodings(rgbframe,facelocation)
    for faces in frame_face_encoding:
        compare_face=face_recognition.compare_faces(known_encoding,faces)
        facedistance=face_recognition.face_distance(known_encoding,faces)
        best_index=np.argmin(facedistance)
        if compare_face[best_index]:
            name=know_faces[best_index]
            bottomleft=(10,100)
            fontface=cv2.FONT_HERSHEY_SIMPLEX
            fontscale=2.0
            color=(255, 0, 0)
            thickness=2
            linetype=2
            cv2.putText(frame,f"{name} Present",bottomleft,fontface,fontscale,color,thickness,linetype)
            if name in students:
                current_time=datetime.now().strftime("%H:%M")
                linewriter.writerow([name,current_time])
                students.remove(name)
    cv2.imshow("Attendance",frame)
    if cv2.waitKey(1)& 0xFF==ord("a"):
        break
videorecord.release()
cv2.destroyAllWindows()
f.close()"""

print("Radhey Radhey")
import csv
import numpy as np
import cv2
from datetime import datetime
import face_recognition

# Initialize video capture
video_capture = cv2.VideoCapture(0)

# Load known face images and get encodings
ansh_image = face_recognition.load_image_file("faces/ansh.jpg")
ansh_encoding = face_recognition.face_encodings(ansh_image)[0]
arushi_image = face_recognition.load_image_file("faces/arushi.jpeg")
arushi_encoding = face_recognition.face_encodings(arushi_image)[0]
known_face_encodings = [ansh_encoding, arushi_encoding]
known_faces = ["ansh", "arushi"]

# Prepare list for attendance tracking
students = known_faces.copy()

# Set up CSV file for attendance
now = datetime.now()
current_date = now.strftime("%y-%m-%d")
f = open(f"{current_date}.csv", "w+", newline="")
linewriter = csv.writer(f)

while True:
    # Capture frame from webcam
    ret, frame = video_capture.read()
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # Find all face locations and face encodings in the frame
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding in face_encodings:
        # Check if the face matches known faces
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        
        # If a match is found, mark attendance
        if matches[best_match_index]:
            name = known_faces[best_match_index]

            # Display the name on the video feed
            font = cv2.FONT_HERSHEY_SIMPLEX
            bottom_left = (10, 100)
            font_size = 1.5
            font_color = (255, 0, 0)
            thickness = 3
            line_type = 2
            cv2.putText(frame, name + " Present", bottom_left, font, font_size, font_color, thickness, line_type)
            
            # Mark attendance if this is the first appearance
            if name in students:
                students.remove(name)
                current_time = datetime.now().strftime("%H:%M")
                linewriter.writerow([name, current_time])

    # Display the video feed
    cv2.imshow("Attendance", frame)

    # Break the loop on pressing 'a'
    if cv2.waitKey(1) & 0xFF == ord("a"):
        break

# Release resources
video_capture.release()
cv2.destroyAllWindows()
f.close()