>## Data Preprocessing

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

![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)


>## Hyperparameter
```python
epoch = 30
batchsize = 128
learning_rate = 0.0001
minibatch = int(len(x_trainset)/batchsize)
minibatch_test = int(len(x_testset)/batchsize)
```
![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)


>## Model
```python
x_train = x_trainset
x_test = x_testset
y_train = y_trainset
y_test = y_testset

x = tf.placeholder(tf.float32, [None, 100, 100, 3])
y = tf.placeholder(tf.float32, [None, 120])
droprate = tf.placeholder(tf.float32)
is_training = tf.placeholder(dtype=tf.bool)
x_img = tf.reshape(x,[-1,100,100,3])

def shuffle(xset, yset):
    combined = list(zip(xset, yset))
    random.shuffle(combined)
    xset[:], yset[:] = zip(*combined)  # 좋은 학습을 위해 shuffle

def conv_batchnormal(input,filter,kernel_size,training):
    conv = tf.layers.conv2d(inputs=input, filters=filter, kernel_size=kernel_size, padding='SAME')
    bnc = tf.layers.batch_normalization(conv, training=training)
    ac = tf.nn.relu(bnc)
    return ac

def pooling(input,pool_size,strides):
    return tf.layers.max_pooling2d(inputs=input, pool_size=pool_size, strides=strides, padding='SAME')

def dropout(input,droprate):
    return tf.layers.dropout(inputs=input,rate=droprate)

def accuracy(input,y):
    predict = tf.nn.softmax(input)
    correct = tf.cast(tf.equal(tf.argmax(y, 1), tf.argmax(predict, 1)), tf.float32)
    return tf.reduce_mean(correct)


def loss(input,y):
    costs = tf.nn.softmax_cross_entropy_with_logits(logits=input, labels=y)
    return tf.reduce_mean(costs)


def VGGNET_19(input,is_training,droprate):
    conv0 = conv_batchnormal(input,64,[3,3],is_training)
    conv1 = conv_batchnormal(conv0,64,[3,3],is_training)
    pool1 = pooling(conv1,[2,2],[2,2])
    drop1 = dropout(pool1,droprate)

    conv2 = conv_batchnormal(drop1, 64, [3, 3], is_training)
    conv3 = conv_batchnormal(conv2, 64, [3, 3], is_training)
    pool2 = pooling(conv3, [2, 2], [2, 2])
    drop2 = dropout(pool2, droprate)

    conv4 = conv_batchnormal(drop2, 128, [3, 3], is_training)
    conv5 = conv_batchnormal(conv4, 128, [3, 3], is_training)
    conv6 = conv_batchnormal(conv5, 128, [3, 3], is_training)
    conv7 = conv_batchnormal(conv6, 128, [3, 3], is_training)
    pool3 = pooling(conv7, [2, 2], [2, 2])
    drop3 = dropout(pool3, droprate)

    conv8 = conv_batchnormal(drop3, 256, [3, 3], is_training)
    conv9 = conv_batchnormal(conv8, 256, [3, 3], is_training)
    conv10 = conv_batchnormal(conv9, 256, [3, 3], is_training)
    conv11 = conv_batchnormal(conv10, 256, [3, 3], is_training)
    pool4 = pooling(conv11, [2, 2], [2, 2])
    drop4 = dropout(pool4, droprate)

    conv12 = conv_batchnormal(drop4, 512, [3, 3], is_training)
    conv13 = conv_batchnormal(conv12, 512, [3, 3], is_training)
    conv14 = conv_batchnormal(conv13, 512, [3, 3], is_training)
    conv15 = conv_batchnormal(conv14, 512, [3, 3], is_training)
    pool5 = pooling(conv15, [2, 2], [2, 2])

    flat = tf.layers.flatten(pool5)
    fc = tf.layers.dense(flat, 4096, use_bias=False)
    afc = tf.nn.relu(fc)
    fc2 = tf.layers.dense(afc, 1024, use_bias=False)
    afc2 = tf.nn.relu(fc2)
    output = tf.layers.dense(afc2, 120, use_bias=False)
    return output

vggnet = VGGNET_19(x_img,is_training,droprate)
eval_accuracy = accuracy(vggnet,y)
cost = loss(vggnet,y)

update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)  # batch normalization을 위한 구문
with tf.control_dependencies(update_ops):
    opt = tf.train.AdamOptimizer(learning_rate=learning_rate).minimize(cost)
'''
Tensor("Relu_1:0", shape=(?, 100, 100, 64), dtype=float32)
Tensor("dropout/Identity:0", shape=(?, 50, 50, 64), dtype=float32)
Tensor("Relu_3:0", shape=(?, 50, 50, 64), dtype=float32)
Tensor("dropout_1/Identity:0", shape=(?, 25, 25, 64), dtype=float32)
Tensor("dropout_2/Identity:0", shape=(?, 13, 13, 128), dtype=float32)
Tensor("dropout_3/Identity:0", shape=(?, 7, 7, 256), dtype=float32)
Tensor("max_pooling2d_4/MaxPool:0", shape=(?, 4, 4, 512), dtype=float32)
Tensor("dense_2/MatMul:0", shape=(?, 120), dtype=float32)
'''
```


![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)


>## Session
```python
with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    for epoch in range(epoch):
        avgcost, trainacc, testacc = 0, 0, 0
        shuffle(x_train, y_train)

        for i in range(batchsize):
            batchx = x_train[i * minibatch:(i + 1) * minibatch]
            batchy = y_train[i * minibatch:(i + 1) * minibatch]
            c, _ = sess.run([cost, opt], feed_dict={x: batchx, y: batchy, droprate: 0.7, is_training: True})
            avgcost += c
        print('epoch = {}\nloss = {:.5f}'.format(epoch, avgcost / batchsize))
        loss_list.append(avgcost / batchsize)

        for i in range(batchsize):
            testx = x_train[i * minibatch_test:(i + 1) * minibatch_test]
            testy = y_train[i * minibatch_test:(i + 1) * minibatch_test]
            acc = sess.run(eval_accuracy, feed_dict={x: testx, y: testy, droprate: 1, is_training: False})
            trainacc += acc
        print('train Accuracy is {:.3f}% !!'.format(trainacc / batchsize * 100))
        train_acc.append(trainacc / batchsize * 100)

        for i in range(batchsize):
            testx = x_test[i * minibatch_test:(i + 1) * minibatch_test]
            testy = y_test[i * minibatch_test:(i + 1) * minibatch_test]
            acc = sess.run(eval_accuracy, feed_dict={x: testx, y: testy, droprate: 1, is_training: False})
            testacc += acc
        print('test Accuracy is {:.3f}% !!\n'.format(testacc / batchsize * 100))
        test_acc.append(testacc / batchsize * 100)

    print('Learning is finished!')
```

![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)


>## Result
![image](https://user-images.githubusercontent.com/44466793/54032651-a0147900-41f5-11e9-9abc-a3e8f56b9898.png)
![image](https://user-images.githubusercontent.com/44466793/54032679-aacf0e00-41f5-11e9-847e-6649394fa643.png)

![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)


>## Discussion

```python 
with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    softmax = sess.run(tf.nn.softmax(vggnet),feed_dict={x:x_test[:10],droprate: 1, is_training: False})

x_test = x_test[:10]
y_test = y_test[:10]

for i in range(10):
    test = softmax[i]
    print(np.argsort(test)[-5:])
    print(np.sort(test)[-5:])
    print('label is ',y_test[i].argmax())
    plt.figure()
    plt.imshow(x_test[i])
    plt.show()
    y1_value = test
    index = np.arange(120)
    plt.bar(index, y1_value, align='center')
    plt.xlabel('class')
    plt.ylabel('probability')
    plt.title('Dog classification softmax')
    plt.xlim( -1, 120)
    plt.ylim( 0, 0.2)
    plt.show()
    print('\n')
```
![image](https://user-images.githubusercontent.com/44466793/54082797-4a0f1500-435e-11e9-9ecb-3c737590542e.png)  
test강아지는 Irish_water_spaniel이고  
softmax 예측 1등인 label은 Irish_setter로 아래의 강아지이다  
![image](https://user-images.githubusercontent.com/44466793/54082824-86db0c00-435e-11e9-9d28-a705993816d6.png)

![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)
![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)

![image](https://user-images.githubusercontent.com/44466793/54082834-aa9e5200-435e-11e9-80bf-47e019023400.png)  
test강아지는 Papillon이고  
softmax 예측 1등인 label은 Japanese_spaniel로 아래의 강아지이다  
![image](https://user-images.githubusercontent.com/44466793/54082841-c6095d00-435e-11e9-9148-702ca7754750.png)  

![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)
![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)

![image](https://user-images.githubusercontent.com/44466793/54082853-e33e2b80-435e-11e9-8944-f2f226167e49.png)  
99%의 확률 예측을 맞췄을 경우에도 2번째로 큰 softmax수치를 보면  
아까 위에서 본 Irish_setter가 나와 두 강아지가 비슷함을 알 수 있으며  
![b](https://user-images.githubusercontent.com/44466793/54031829-2e3b3000-41f3-11e9-9794-28d320b7b96e.PNG)  
![image](https://user-images.githubusercontent.com/44466793/54082867-26000380-435f-11e9-9ef0-7e296a47bfdd.png)  
위 그림은 예측 확률이 가장 낮은 5개의 class 중 하나인데  
사람이 보기에도 유사성이 깊지 않다는 것을 확인할 수 있었습니다.