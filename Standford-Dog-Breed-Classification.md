### Data Preprocessing

***
```python
import os
import cv2
import tensorflow as tf
import random
import numpy as np
random.seed(777)
path_dir = 'Resized_Images_224'         # 가져올 파일들이 있는 directory path
file_list = os.listdir(path_dir)        # path 에 존재하는 파일 목록 가져오기
file_list.sort()                        # 파일 이름 순서대로 정렬

x_trainset = []
y_trainset=[]
x_testset=[]
y_testset=[]

label=0
for item in file_list:             #폴더중 개종류 폴더 하나 선택
    print(item)
    path_dir = 'Resized_Images_224\\'+item+'\\'  #폴더안에 폴더로 path
    file_list_list = os.listdir(path_dir)                #한종류 폴더 안에 jpg 리스트
    file_size = len(file_list_list)
    for image in file_list_list:                          #jpg 하나씩 가져오기
        if num < file_size*0.8:
            x_trainset.append(cv2.resize(cv2.imread(path_dir+image),
            dsize=(100, 100), interpolation = cv2.INTER_CUBIC))    #x_train에 numpy형태로 하나씩 넣기
            y_trainset.append(label)                       #한종류 끝날때까지 같은 숫자 label부여
        else:
            x_testset.append(cv2.resize(cv2.imread(path_dir+image),
            dsize=(100, 100), interpolation = cv2.INTER_CUBIC))
            y_testset.append(label)
        num+=1
    label+=1

combined = list(zip(x_trainset, y_trainset))
random.shuffle(combined)
x_trainset[:], y_trainset[:] = zip(*combined)        #좋은 학습을 위해 shuffle



ytrainset=[]
ytestset=[]
for one_pos in y_trainset: #onehot_encoding
    x = np.zeros(120)
    np.put(x, one_pos, 1)
    ytrainset.extend(x)
for one_pos in y_testset: #onehot_encoding
    x = np.zeros(120)
    np.put(x, one_pos, 1)
    ytestset.extend(x)

y_trainset=np.reshape(ytrainset,[-1,120])
y_testset=np.reshape(ytestset,[-1,120])

```
Trainset | Testset
---- | ---- 
(16508, 100, 100, 3) | (4072, 100, 100, 3)
