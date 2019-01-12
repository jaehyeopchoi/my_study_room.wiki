linear regression과 softmax regression을 공부하고 

처음으로 접하게 된 dataset입니다.

MNIST 는 간단한 컴퓨터 비전 데이터 세트로, 아래와 같이 

손으로 쓰여진 이미지들로 구성되어 있습니다.

![a](https://user-images.githubusercontent.com/44466793/51072923-ac280280-16ac-11e9-9424-905399f4d731.PNG)

위와 같은 이미지들에게 각각 숫자에 맞게 label들이 붙어 있습니다.

또한 mnist는 55000개의 학습 데이터 (mnist.train), 10000개의 테스트 데이터 (mnist.test) 

및 5000개의 검증 데이터 (mnist.validation) 세 부분으로 나누어져 있습니다.

각 이미지는 가로, 세로가 각 28픽셀입니다. 

우리는 이걸 숫자로 구성된 큰 행렬로 취급할 수 있습니다.

![a](https://user-images.githubusercontent.com/44466793/51072943-05903180-16ad-11e9-84c7-0aab2abf9e77.PNG)

나머지는 코드 분석에서 보도록 하겠습니다.

[MNIST code 분석](https://github.com/jaehyeopchoi/my_strudy_room/wiki/MNIST-code%EB%B6%84%EC%84%9D)