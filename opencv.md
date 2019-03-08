### 이미지 띄우기
~~~python
import cv2
img = cv2.imread('lenna.PNG', cv2.IMREAD_COLOR) # 이미지를 읽음
print(img)
cv2.imshow('image', img)
cv2.waitKey(3000) #3초동안 사진을 띄워놓음
~~~

cv2.IMREAD_COLOR: 컬러 이미지로 로드함. 이미지의 투명한 부분은 모두 무시됨.   
                  디폴트 플래그. 정수값은 1    
cv2.IMREAD_GRAYSCALE: 흑백 이미지로 로드함. 정수값은 0  
cv2.IMREAD_UNCHANGED: 알파채널(Alpha-channel)을 포함하여 이미지 그대로 로드함. 정수값은 -1  


![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

***
### 이미지 사이즈 조절



![image](https://user-images.githubusercontent.com/44466793/52687611-0e1ea500-2f96-11e9-97b9-4a00e4fd73c6.png)
~~~python
resize = cv2.resize(img,None,fx = 0.5, fy= 0.5, interpolation = cv2.INTER_CUBIC)
cv2.imshow('image2',resize)
cv2.waitKey(3000)
~~~


![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

***
### 노트북카메라 띄우기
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

cap.read()는 재생되는 비디오의 한 프레임씩 읽습니다.   
비디오 프레임을 제대로 읽었다면 ret 값이 True가 되고, 실패하면 False가 됩니다.   
필요한 경우, ret 값을 체크하여 비디오 프레임을 제대로 읽었는지 확인할 수 있습니다. 읽은 프레임은 frame 입니다.  
오픈한 cap 객체를 cap.release() 함수를 이용해 반드시 해제합니다. 그리고 생성한 모든 윈도우를 제거합니다.

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

***
### 픽셀조작하기
~~~python
import cv2

img = cv2.imread('lenna.PNG')
pix = img[340,200] #이미지의 340,200 부분의 BGR을 가져오게됨
print(img.shape)      #(591,591,3)
print(img.size)       #1047843
print(img.dtype)      #uint8
print(pix)           #(32,32,46)
cut = img[:300, :300] # 사진이 잘리게 됨
b, g, r = cv2.split(img) #사진의 b,g,r로 나뉘게 됨 
~~~

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

***

### Threshold

cv2.threshold(img, threshold_value, value, flag)

img: Grayscale 이미지  
threshold_value: 픽셀 문턱값  
value: 픽셀 문턱값보다 클 때 적용되는 최대값(적용되는 플래그에 따라 픽셀 문턱값보다 작을 때 적용되는 최대값)  
flag: 문턱값 적용 방법 또는 스타일  
cv2.THRESH_BINARY: 픽셀 값이 threshold_value 보다 크면 value, 작으면 0으로 할당  
cv2.THRESH_BINARY_INV: 픽셀 값이 threshold_value 보다 크면 0, 작으면 value로 할당  
cv2.THRESH_TRUNC: 픽셀 값이 threshold_value 보다 크면 threshold_value, 작으면 픽셀 값 그대로 할당   
cv2.THRESH_TOERO: 픽셀 값이 threshold_value 보다 크면 픽셀 값 그대로, 작으면 0으로 할당   
cv2.THRESH_TOZERO_INV: 픽셀 값이 threshold_value 보다 크면 0, 작으면 픽셀 값 그대로 할당   

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

***
### 이미지 필터링

~~~python
import cv2
import numpy as np

def bluring():
    img = cv2.imread('lenna.PNG')            #기본이미지
    blur = cv2.blur(img,(20,20))             #블러링필터  ( , ) 는 필터 커널사이즈
    medianblur = cv2.medianBlur(img,21)      #median블러링필터   숫자는 valxval 크기 박스로 다 평균

    print(img.shape)                 #크기를 알 수 있음 (591, 591, 3)

    img = cv2.resize(img,None, fx=0.5, fy = 0.5)          #커서 사이즈 반으로 변경
    blur = cv2.resize(blur, None, fx=0.5, fy=0.5)
    medianblur = cv2.resize(medianblur, None, fx=0.5, fy=0.5)

    cv2.imshow('original', img)
    cv2.imshow('bluring',blur)
    cv2.imshow('medianblur',medianblur)
    cv2.waitKey(20000)
    cv2.destroyAllWindows()

bluring()
~~~

![a](https://user-images.githubusercontent.com/44466793/52695369-ac6b3480-2faf-11e9-821c-8c5f823a7614.PNG)

이미지 블러링은 LPF 커널을 이미지에 적용하여 달성된다.      
이미지 블러링은 노이즈 제거를 수행하는데 유용하다.       
LPF는 이미지의 노이즈나 모서리 등과 같은 고주파 부분을 제거함으로써    
edge가 무뎌지게 되고 결과적으로 이미지 블러링 효과가 도출된다.



![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

![b](https://user-images.githubusercontent.com/44466793/52687580-ecbdb900-2f95-11e9-99f7-90c61e78b84b.PNG)

***
### 얼굴찾기
~~~python
import numpy as np
import cv2

font = cv2.FONT_HERSHEY_SIMPLEX
def faceDEtect():
    eye_detect = False
    face_cascade = cv2.CascadeClassifier('haarcascade_frontface.xml')
    eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')
    info = ''
    try:
        cap = cv2.VideoCapture(0)
    except:
        print('카메라 로딩실패')
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if eye_detect:
            info = 'Eye Detection On'
        else:
            info = 'Eye Detection Off'

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        cv2.putText(frame, info, (5,15), font, 0.5, (255, 0, 255),1)

        for(x, y, w, h) in faces:
            cv2.rectangle(frame,(x,y), (x+w, y+h), (255,0, 0),2)
            cv2.putText(frame, 'Detected Face', (x-5, y-5), font, 0.5, (255, 255, 0), 2)
            if eye_detect:
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

        cv2.imshow('frame', frame)
        k = cv2.waitKey(30)
        if k ==ord('i'):
            eye_detect = not eye_detect
        if k == 27:
            break
    cap.release()
    cv2.destroyAllWindows()

faceDEtect()
~~~