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

위의 코드는 먼저 가장 