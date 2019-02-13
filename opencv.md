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
