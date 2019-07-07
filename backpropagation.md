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
## Forward Part
간단한 예시를 통해 backpropagation에 대해 알아보겠습니다.  
![image](https://user-images.githubusercontent.com/44466793/60767402-837c4500-a0f2-11e9-8cc3-ec611c89b1d7.png)


Error측정방식, learningrate, 가중치 업데이트방법과 activate function을 설정한 후  
아래의 식을 풀어보도록 하겠습니다.  
![Untitled](https://user-images.githubusercontent.com/44466793/60758106-4c545800-a04e-11e9-8678-41097281db78.png)  
![b](https://user-images.githubusercontent.com/44466793/60757690-bd910c80-a048-11e9-8591-18e754a40510.PNG)  
![image](https://user-images.githubusercontent.com/44466793/60758459-dd78fe00-a051-11e9-9b9c-460059347a8e.png)

먼저 하나의 순전파 **H1**에 대해 풀게되면 아래와 같은 값을 가질 수 있습니다.
마찬가지로 **H2,y1,y2**에 대해서도 똑같이 계산할 수 있습니다.  
![image](https://user-images.githubusercontent.com/44466793/60758590-bcb1a800-a053-11e9-9c71-e8eb3d35d915.png)  
![KakaoTalk_20190707_011232120](https://user-images.githubusercontent.com/44466793/60758641-5c6f3600-a054-11e9-81e0-bef706955f37.jpg)  
![bb](https://user-images.githubusercontent.com/44466793/60758552-21b8ce00-a053-11e9-8c4a-c4735b8b155e.PNG)   

***

## Backward Part

![image](https://user-images.githubusercontent.com/44466793/60767435-22a13c80-a0f3-11e9-9eeb-434dc68afdc7.png)  
- 여기에서 weight(가중치)를 업데이트 해줍니다.  
**<consider w5>**  
- 먼저 output으로부터 첫 번째 층에 위치한 w5를 먼저 역전파를 통해
  업데이트 시켜보겠습니다.
- Chain Rule을 통해 나누어서 계산을 할 수 있습니다.  
- 구해진 값을 이용하여 위에서 정해둔 업데이트 방식을 통해   
   w5를 새로운 값으로 업데이트합니다.  
#### Updating weight w5 ~ w8 
![image](https://user-images.githubusercontent.com/44466793/60767560-b293b600-a0f4-11e9-82b6-224d38a1a70c.png)  
![image](https://user-images.githubusercontent.com/44466793/60767715-66e20c00-a0f6-11e9-8f0b-ceb465c3c816.png)  
![image](https://user-images.githubusercontent.com/44466793/60767719-6ba6c000-a0f6-11e9-9a63-e83daafc8fba.png)
 
![image](https://user-images.githubusercontent.com/44466793/60767773-3e0e4680-a0f7-11e9-8305-a7d23704479c.png)  
- 같은 방법을 통해 w6 ~w8까지 업데이트 할 수 있습니다.  
![image](https://user-images.githubusercontent.com/44466793/60768316-153d7f80-a0fe-11e9-869b-fc2dea56743f.png)  
![bb](https://user-images.githubusercontent.com/44466793/60758552-21b8ce00-a053-11e9-8c4a-c4735b8b155e.PNG)    


#### Updating weight w1 ~ w4 
- w1~w4는 layer를 더 들어가기 때문에 계산이 조금 더 복잡합니다.  
![image](https://user-images.githubusercontent.com/44466793/60768188-fee2f400-a0fc-11e9-9022-475e165a2f50.png)  
![image](https://user-images.githubusercontent.com/44466793/60768361-3f8f3d00-a0fe-11e9-9f97-10ec906f5058.png)  
- 같은 방법을 통해 w2 ~w4까지 업데이트 할 수 있습니다.  
![image](https://user-images.githubusercontent.com/44466793/60768388-6a799100-a0fe-11e9-8fe8-087f8d6f16c0.png)








