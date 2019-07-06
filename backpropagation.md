---
layout: post
title:  "MNIST code"
subtitle:   "MNIST code"
categories: devlog
tags: code
comments: true
---

- backpropagation(역전파)에 대해 적어놓은 글입니다

![b](https://user-images.githubusercontent.com/44466793/60757690-bd910c80-a048-11e9-8591-18e754a40510.PNG)  

예전 머신러닝을 공부하기 시작했을 때 처음으로 신기하면서도    
가장 매력적이었던 것은 **backpropagation**이었습니다.    
input부터 output까지 쭉 계산을 통해 오는 것을 순전파이고 그것을 역으로 돌아가는 것을 역전파라 부릅니다.  
또한 이는 네트워크 전체에 대해 반복적인 Chain rule을 적용하여 Gradient를 계산하는 방법입니다. 

![bb](https://user-images.githubusercontent.com/44466793/60758552-21b8ce00-a053-11e9-8c4a-c4735b8b155e.PNG)   
***
우리는 순전파를 통해 얻은 가중치를 역전파를 통해 업데이트 할 수 있습니다.  
먼저 간단하게 아래와 같은 식을 통해서 서로간의 관계가 어떻게 되는지 확인할 수 있습니다. 

![캡처](https://user-images.githubusercontent.com/44466793/60757746-6ccde380-a049-11e9-87f7-ca2e91a59669.PNG)  
![b](https://user-images.githubusercontent.com/44466793/60757690-bd910c80-a048-11e9-8591-18e754a40510.PNG)     


***
간단한 예시를 통해 backpropagation에 대해 알아보겠습니다.  
![image](https://user-images.githubusercontent.com/44466793/60758524-b3740b80-a052-11e9-82a4-c8d0e4043c18.png)  

Error측정방식, learningrate, 가중치 업데이트방법과 activate function을 설정한 후  
아래의 식을 풀어보도록 하겠습니다.  
![Untitled](https://user-images.githubusercontent.com/44466793/60758106-4c545800-a04e-11e9-8678-41097281db78.png)  
![b](https://user-images.githubusercontent.com/44466793/60757690-bd910c80-a048-11e9-8591-18e754a40510.PNG)  
![image](https://user-images.githubusercontent.com/44466793/60758459-dd78fe00-a051-11e9-9b9c-460059347a8e.png)

먼저 하나의 순전파 **H1**에 대해 풀게되면 아래와 같은 값을 가질 수 있습니다.
마찬가지로 **H2,y1,y2**에 대해서도 똑같이 계산할 수 있습니다.  
![image](https://user-images.githubusercontent.com/44466793/60758590-bcb1a800-a053-11e9-9c71-e8eb3d35d915.png)  
![KakaoTalk_20190707_011232120](https://user-images.githubusercontent.com/44466793/60758641-5c6f3600-a054-11e9-81e0-bef706955f37.jpg)  





'하이' 하인ㄴㄴㄴ




