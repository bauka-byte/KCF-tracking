import cv2

# KCF трекері
tracker_kcf = cv2.legacy.TrackerKCF_create()

# MOSSE трекері
tracker_mosse = cv2.legacy.TrackerMOSSE_create()

cap = cv2.VideoCapture(0)
ret, frame = cap.read()

roi = cv2.selectROI("Алғашқы кадр", frame, False)
cv2.destroyWindow("Алғашқы кадр")

# ROI тексеру
if roi == (0,0,0,0):
    print("❌ ROI таңдалмады! Бағдарлама тоқтайды.")
    cap.release()
    cv2.destroyAllWindows()
    exit()

tracker_kcf = cv2.legacy.TrackerKCF_create()
tracker_kcf.init(frame, roi)

# Екі трекерді де инициализациялау
tracker_kcf.init(frame, roi)
tracker_mosse.init(frame, roi)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    ok1, box1 = tracker_kcf.update(frame)
    ok2, box2 = tracker_mosse.update(frame)

    if ok1:
        x, y, w, h = [int(v) for v in box1]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, "KCF", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    if ok2:
        x, y, w, h = [int(v) for v in box2]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(frame, "MOSSE", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    cv2.imshow("KCF vs MOSSE", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
