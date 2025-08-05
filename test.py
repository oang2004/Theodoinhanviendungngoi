from ultralytics import YOLO
import cv2
import time

model = YOLO("yolov8m.pt")  # Bạn có thể thay bằng yolov8s.pt, yolov8n.pt cho nhẹ hơn
video_path = "../test.mp4"
cap = cv2.VideoCapture(0)

PERSON_ID = 0
CHAIR_ID = 56  # Lưu ý: YOLOv8 không detect CHAIR nếu không có class đó

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA + 1)
    interH = max(0, yB - yA + 1)
    interArea = interW * interH
    if interArea == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    areaB = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    return interArea / float(areaA + areaB - interArea)

chair_timers = []
chair_elapsed = []
fps = cap.get(cv2.CAP_PROP_FPS)
width, height = 640, 480
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('../yolov5/output_v8.mp4', fourcc, fps, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (width, height))
    results = model(frame)[0]

    persons = []
    chairs = []

    for r in results.boxes:
        cls = int(r.cls.item())
        conf = r.conf.item()
        if conf < 0.4:
            continue

        x1, y1, x2, y2 = map(int, r.xyxy[0])
        box = [x1, y1, x2, y2]

        if cls == PERSON_ID:
            persons.append(box)
        elif cls == CHAIR_ID:
            chairs.append(box)

    # Vẽ người
    for person in persons:
        cv2.rectangle(frame, (person[0], person[1]), (person[2], person[3]), (0, 255, 0), 2)

    if len(chair_timers) != len(chairs):
        chair_timers = [None] * len(chairs)
        chair_elapsed = [0] * len(chairs)

    chair_has_person = [False] * len(chairs)
    for i, chair in enumerate(chairs):
        for p in persons:
            if compute_iou(chair, p) > 0.05:
                chair_has_person[i] = True
                break

    for i, c in enumerate(chairs):
        if chair_has_person[i]:
            chair_timers[i] = None
            chair_elapsed[i] = 0
        else:
            if chair_timers[i] is None:
                chair_timers[i] = time.time()
            chair_elapsed[i] = time.time() - chair_timers[i]
            cv2.rectangle(frame, (c[0], c[1]), (c[2], c[3]), (0, 0, 255), 2)
            cv2.putText(frame, f"Empty Chair", (c[0], c[1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(frame, f"Away: {int(chair_elapsed[i])}s", (c[0], c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Staff Tracking YOLOv8", frame)
    out.write(frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()
