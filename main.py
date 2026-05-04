import cv2
import numpy as np

# img = cv2.imread('img.png')
# resized_img = cv2.resize(img, (300, 300))
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)


classNames=[]
classFile="coco.names"
with open(classFile,'rt') as f:
    classNames=f.read().rstrip('\n').split('\n')

configPath= 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
weightsPath= 'frozen_inference_graph.pb'


net= cv2.dnn_DetectionModel(configPath, weightsPath)
net.setInputSize(320,320)
net.setInputScale(1.0 / 127.5)
# net.setInput(127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

while True:
    success, img = cap.read()
    classIds, confidences, boxes = net.detect(img,confThreshold=0.5)

    print(classIds,boxes)

    if len(classIds) != 0:
        for classId , confidence, box in zip(classIds.flatten(), confidences.flatten(), boxes):
            cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 2)
            cv2.putText(img,classNames[classId-1].upper(),(box[0]+10,box[1]+30),cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,255), 2)

    cv2.imshow('image', img)
    cv2.waitKey(1)