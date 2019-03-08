### MNIST with softmax

~~~python
import tensorflow as tf
import random
import matplotlib.pyplot as plt
from tensorflow.examples.tutorials.mnist import input_data

mnist = input_data.read_data_sets('MNIST/',one_hot=True)
batch_size = 100
train_epoch = 15

X = tf.placeholder(tf.float32,[None,784])
Y = tf.placeholder(tf.float32,[None,10])
W = tf.Variable(tf.random_normal([784,10]))
b = tf.Variable(tf.random_normal([10]))
hypothesis = tf.matmul(X,W)+b


cost = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=hypothesis, labels=Y))
optimizer = tf.train.AdamOptimizer(learning_rate=0.05).minimize(cost)

with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    for epoch in range(train_epoch):
        avgcost = 0
        total_batch = int(mnist.train.num_examples/batch_size)
        for i in range(total_batch):
            batch_x, batch_y = mnist.train.next_batch(batch_size)
            loss, _ = sess.run([cost,optimizer],feed_dict={X:batch_x,Y:batch_y})
            avgcost +=loss/total_batch

    print('Finish Learning!!')

    correct_prediction = tf.equal(tf.argmax(hypothesis,1),tf.argmax(Y,1))
    accuracy = tf.reduce_mean(tf.cast(correct_prediction,tf.float32))
    acc = sess.run(accuracy,feed_dict={X:mnist.test.images,Y:mnist.test.labels})
    acc *=100
    print('Accuracy = {:.2f}%'.format(acc))
    print('\nstart testing')
    r = random.randint(0,mnist.test.num_examples-1)
    print('r = {}'.format(r))
    print('Labels : ',sess.run(tf.argmax(mnist.test.labels[r:r+1],1)))
    print('Prediction : ',sess.run(tf.argmax(hypothesis,1),feed_dict={X:mnist.test.images[r:r+1]}))
~~~

위의 코드는 먼저 가장 간단한 방법으로 softmax를 통해서 MNIST를 분석한 코드입니다.
이를 통해 test를 해주면 약 88%가 나옵니다.  
![a](https://user-images.githubusercontent.com/44466793/51072410-9b26c380-16a3-11e9-8689-20b987d7e803.PNG)

![b](https://user-images.githubusercontent.com/44466793/51072427-e7720380-16a3-11e9-8d61-eb262019cda0.PNG)

***
### MNIST with Neural Nets
~~~python
import tensorflow as tf
import random
import matplotlib.pyplot as plt
from tensorflow.examples.tutorials.mnist import input_data

mnist = input_data.read_data_sets('MNIST/',one_hot=True)
batch_size = 100
train_epoch = 15

X = tf.placeholder(tf.float32,[None,784])
Y = tf.placeholder(tf.float32,[None,10])
W = tf.Variable(tf.random_normal([784,256]))
b = tf.Variable(tf.random_normal([256]))
L1 = tf.nn.relu(tf.matmul(X,W)+b)

W1 = tf.Variable(tf.random_normal([256,256]))
b1 = tf.Variable(tf.random_normal([256]))
L2 = tf.nn.relu(tf.matmul(L1,W1)+b1)

W2 = tf.Variable(tf.random_normal([256,10]))
b2 = tf.Variable(tf.random_normal([10]))
hypothesis = tf.matmul(L2,W2)+b2


cost = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=hypothesis, labels=Y))
optimizer = tf.train.AdamOptimizer(learning_rate=0.01).minimize(cost)

with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    for epoch in range(train_epoch):
        avgcost = 0
        total_batch = int(mnist.train.num_examples/batch_size)
        for i in range(total_batch):
            batch_x, batch_y = mnist.train.next_batch(batch_size)
            loss, _ = sess.run([cost,optimizer],feed_dict={X:batch_x,Y:batch_y})
            avgcost +=loss/total_batch

    print('Finish Learning!!')

    correct_prediction = tf.equal(tf.argmax(hypothesis,1),tf.argmax(Y,1))
    accuracy = tf.reduce_mean(tf.cast(correct_prediction,tf.float32))
    acc = sess.run(accuracy,feed_dict={X:mnist.test.images,Y:mnist.test.labels})
    acc *=100
    print('Accuracy = {:.2f}%'.format(acc))
    print('\nstart testing')
    r = random.randint(0,mnist.test.num_examples-1)
    print('r = {}'.format(r))
    print('Labels : ',sess.run(tf.argmax(mnist.test.labels[r:r+1],1)))
    print('Prediction : ',sess.run(tf.argmax(hypothesis,1),feed_dict={X:mnist.test.images[r:r+1]}))
~~~
확률을 더 높히기 위해 좀더 깊게 neural nets을 사용하고 relu를 이용하게 됩니다.
그러면 약 96%까지 올릴 수 있게됩니다.
![a](https://user-images.githubusercontent.com/44466793/51072445-125c5780-16a4-11e9-8e27-19f78848eb10.PNG)

![b](https://user-images.githubusercontent.com/44466793/51072427-e7720380-16a3-11e9-8d61-eb262019cda0.PNG)


***
### MNIST with deep neural nets and dropout
~~~python
import tensorflow as tf
import random
from tensorflow.examples.tutorials.mnist import input_data

mnist = input_data.read_data_sets("MNIST_data/", one_hot=True)


learning_rate = 0.001
training_epochs = 15
batch_size = 100
total_batch = int(mnist.train.num_examples / batch_size)


X = tf.placeholder(tf.float32, [None, 784])
Y = tf.placeholder(tf.float32, [None, 10])


keep_prob = tf.placeholder(tf.float32)


W1 = tf.get_variable("W1", shape=[784, 512],
                     initializer=tf.contrib.layers.xavier_initializer())
b1 = tf.Variable(tf.random_normal([512]))
L1 = tf.nn.relu(tf.matmul(X, W1) + b1)
L1 = tf.nn.dropout(L1, keep_prob=keep_prob)

W2 = tf.get_variable("W2", shape=[512, 512],
                     initializer=tf.contrib.layers.xavier_initializer())
b2 = tf.Variable(tf.random_normal([512]))
L2 = tf.nn.relu(tf.matmul(L1, W2) + b2)
L2 = tf.nn.dropout(L2, keep_prob=keep_prob)

W3 = tf.get_variable("W3", shape=[512, 512],
                     initializer=tf.contrib.layers.xavier_initializer())
b3 = tf.Variable(tf.random_normal([512]))
L3 = tf.nn.relu(tf.matmul(L2, W3) + b3)
L3 = tf.nn.dropout(L3, keep_prob=keep_prob)

W4 = tf.get_variable("W4", shape=[512, 512],
                     initializer=tf.contrib.layers.xavier_initializer())
b4 = tf.Variable(tf.random_normal([512]))
L4 = tf.nn.relu(tf.matmul(L3, W4) + b4)
L4 = tf.nn.dropout(L4, keep_prob=keep_prob)

W5 = tf.get_variable("W5", shape=[512, 10],
                     initializer=tf.contrib.layers.xavier_initializer())
b5 = tf.Variable(tf.random_normal([10]))
hypothesis = tf.matmul(L4, W5) + b5


cost = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(
    logits=hypothesis, labels=Y))
optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate).minimize(cost)


sess = tf.Session()
sess.run(tf.global_variables_initializer())


for epoch in range(training_epochs):
    avg_cost = 0

    for i in range(total_batch):
        batch_xs, batch_ys = mnist.train.next_batch(batch_size)
        feed_dict = {X: batch_xs, Y: batch_ys, keep_prob: 0.7}
        c, _ = sess.run([cost, optimizer], feed_dict=feed_dict)
        avg_cost += c / total_batch

    print('Epoch:', '%04d' % (epoch + 1), 'cost =', '{:.9f}'.format(avg_cost))

print('Learning Finished!')

# Test model and check accuracy
correct_prediction = tf.equal(tf.argmax(hypothesis, 1), tf.argmax(Y, 1))
accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))
print('Accuracy:', sess.run(accuracy, feed_dict={
      X: mnist.test.images, Y: mnist.test.labels, keep_prob: 1}))

# Get one and predict
r = random.randint(0, mnist.test.num_examples - 1)
print("Label: ", sess.run(tf.argmax(mnist.test.labels[r:r + 1], 1)))
print("Prediction: ", sess.run(
    tf.argmax(hypothesis, 1), feed_dict={X: mnist.test.images[r:r + 1], keep_prob: 1}))
~~~
neural net을 더 깊고 넓게 한다음 dropout을 이용하면 결국 accuracy가 98%가 되게 합니다.