**Linear regression**이란 우리말로 회귀분석으로 주어진 데이터가 어떤 함수로부터 

생성되었는가를 알아보는 '함수 관계'를 추측하는 것을 의미합니다.

![11](https://user-images.githubusercontent.com/44466793/50813700-9340e980-135a-11e9-886a-eaad7fe56c9b.PNG)

예를 들어 1시간을 공부하면 10점, 2시간을 공부하면 20점, 3시간을 공부하면 30점이라는 

데이터가 있을 때 우리는 linear regression을 통하여 임의의 x시간을 공부할 때

몇점을 맞을지 알 수 있습니다. 

__________________________________________________________________________________________

이러한 1차 함수 관계를 알기 위해서 W와 b에 임의의 값을 넣은

H(x) = W * x + b 라는 **Hypothesis**를 세워야 합니다.

그런 다음 학습을 통해 데이터에 맞는 W와 b를 찾아 

가장 적합한 Hypothesis를 찾아야합니다.

![b](https://user-images.githubusercontent.com/44466793/50813730-ace23100-135a-11e9-9cef-0cd9acbc3264.PNG)

적합한 Hypothesis를 찾는 방법은 실제 데이터와 Hypothesis 사이의 오류인 **cost**가

가장 작아야 합니다.

cost는 Hypothesis에서 실제 값 y를 빼준 데이터들을 모아 평균을 해주면 되고

따라서 이를 적용해주면 cost 함수는 W,b에 대한 함수가 됩니다.

![11](https://user-images.githubusercontent.com/44466793/50814046-a30cfd80-135b-11e9-923c-09623dc28969.PNG)

(데이터들이 +,-값이 둘다 나오기 때문에 제곱을 해주었습니다.)



![b](https://user-images.githubusercontent.com/44466793/50813730-ace23100-135a-11e9-9cef-0cd9acbc3264.PNG)


그럼 컴퓨터는 어떤 방법을 통해 자동으로 cost를 줄여나갈까?

여기서 중요한 함수 tf.train.GradientDescentOptimizer가 나오게 됩니다. 이 함수는 

gardient descent알고리즘으로써 해석 그대로 경사타고 내려오기입니다.

W를 수정해 나갈 때 cost를 사용하게 되는데 가장 적합한 W를 찾기 위해 learning_rate라는 것을

임의의로 설정해 주고 W = W - (learning_rate)*cost미분값 을 해주어 

cost를 minimize해가면서 조금씩 W를 수정해 나갑니다.

이때 learning_rate가 너무 크면 overshooting되어 nan(Not A Number)이 되고

너무 작으면 변화가 작아 적합한 W찾기가 힘드므로 적절한 learning_rate 설정이 필요합니다.

![b](https://user-images.githubusercontent.com/44466793/50813730-ace23100-135a-11e9-9cef-0cd9acbc3264.PNG)

이 방법을 거치게 되면 결과적으로 cost를 가장 작게 만드는 W와 b를 구할 수 있게 될 것이고

이는 머신러닝(Linear Regression모델)의 목표가 됩니다.



[code분석page](https://github.com/jaehyeopchoi/my_strudy_room/wiki/Linear-regression_code%EB%B6%84%EC%84%9D)


















