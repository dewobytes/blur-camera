import cv2

for i in range(10):
    cam = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if cam.isOpened():
        ret, frame = cam.read()

        if ret:
            print(f"Kamera ditemukan pada index: {i}")
            cv2.imshow(f"Kamera Index {i}", frame)
            cv2.waitKey(2000)

        cam.release()

cv2.destroyAllWindows()