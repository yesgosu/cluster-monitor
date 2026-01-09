import cv2

print("로지텍 웹캠 테스트...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("카메라 열기 실패!")
else:
    print("카메라 열림!")
    ret, frame = cap.read()
    if ret:
        print(f"프레임 크기: {frame.shape}")
        cv2.imshow("Test", frame)
        cv2.waitKey(0)
    else:
        print("프레임 읽기 실패!")
    
cap.release()
cv2.destroyAllWindows()