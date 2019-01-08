**아래 코드는 code에 들어가시면 regression.py의 이름으로 있습니다**


![11](https://user-images.githubusercontent.com/44466793/50814346-ba98b600-135c-11e9-874c-4168659c0ea1.PNG)

![b](https://user-images.githubusercontent.com/44466793/50814488-31ce4a00-135d-11e9-8a11-a2fe5910bb3d.PNG)


________________________________________________________________________________________

![11](https://user-images.githubusercontent.com/44466793/50814604-9e494900-135d-11e9-81aa-0c4813c8c97b.PNG)


먼저 필요한 tensorflow를 사용하기 위해 import tensorflow as tf를 해줍니다.

아래의 numpy와 matplotlib은 이번 코드에서는 사용하지는 않고 습관적으로 넣게 되었습니다.

그런 다음 x_data(input)와 y_data(output)의 이름으로 데이터들을 입력해줍니다.

![b](https://user-images.githubusercontent.com/44466793/50814488-31ce4a00-135d-11e9-8a11-a2fe5910bb3d.PNG)


________________________________________________________________________________________

![11](https://user-images.githubusercontent.com/44466793/50814684-d6508c00-135d-11e9-852a-2abdf7dd13a8.PNG)

W(weight)와 b(bias)를 임의의 수로 random하게 지정해 줍니다.

그리고 나중에 x_data와 y_data를 넣어줄  PlaceHolder데이터를 X,Y로 정의하겠습니다.

![b](https://user-images.githubusercontent.com/44466793/50814488-31ce4a00-135d-11e9-8a11-a2fe5910bb3d.PNG)


________________________________________________________________________________________

![11](https://user-images.githubusercontent.com/44466793/50814966-d0a77600-135e-11e9-8ba4-5d4a87cda3fd.PNG)

Hypothesis = W*x + b로 설정하고 cost는 

