~~~python
import cv2
img = cv2.imread('lenna.PNG', cv2.IMREAD_COLOR) # 이미지를 읽음
print(img)
cv2.imshow('image', img)
cv2.waitKey(3000) #3초동안 사진을 띄워놓음
~~~

cv2.IMREAD_COLOR: 컬러 이미지로 로드함. 이미지의 투명한 부분은 모두 무시됨. 디폴트 플래그. 정수값은 1

cv2.IMREAD_GRAYSCALE: 흑백 이미지로 로드함. 정수값은 0

cv2.IMREAD_UNCHANGED: 알파채널(Alpha-channel)을 포함하여 이미지 그대로 로드함. 정수값은 -1


![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)




![image](https://user-images.githubusercontent.com/44466793/52687611-0e1ea500-2f96-11e9-97b9-4a00e4fd73c6.png)
~~~python
resize = cv2.resize(img,None,fx = 0.5, fy= 0.5, interpolation = cv2.INTER_CUBIC)
cv2.imshow('image2',resize)
cv2.waitKey(3000)
~~~


![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

~~~python
import cv2
import numpy as np

def showvideo():
    try:
        print('카메라를 구동합니다')
        cap = cv2.VideoCapture(0) #0은 웹캠이 하나일 시
    except:
        print('카메라 구동 실패')
        return
    cap.set(3,480) #폭을 480으로
    cap.set(4,320) #높이를 320으로

    while True:
        ret, frame = cap.read() #한프레임씩 읽음

        if not ret:
            print('비디오 읽기 오류')
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #흑백으로 반환
        cv2.imshow('video',gray)

        k = cv2.waitKey(1)& 0xFF
        if k ==27:
            break
    cap.release()
    cv2.destroyAllWindows()

showvideo()
~~~

cap.read()는 재생되는 비디오의 한 프레임씩 읽습니다. 비디오 프레임을 제대로 읽었다면 ret 값이 True가 되고, 실패하면 False가 됩니다. 필요한 경우, ret 값을 체크하여 비디오 프레임을 제대로 읽었는지 확인할 수 있습니다. 읽은 프레임은 frame 입니다.

오픈한 cap 객체를 cap.release() 함수를 이용해 반드시 해제합니다. 그리고 생성한 모든 윈도우를 제거합니다.
