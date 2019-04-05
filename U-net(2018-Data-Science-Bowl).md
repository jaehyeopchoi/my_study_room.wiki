기본적인 U-net을 공부하고 이를 활용하기 위하여  
작년 Kaggle Competition이였던 2018 Data Science Bowl의  
DataSet을 이용하여 model을 짜보았습니다.  


```python
import os
import sys
import random
import warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from tqdm import tqdm
from itertools import chain
from skimage.io import imread, imshow, imread_collection, concatenate_images
from skimage.transform import resize
from skimage.morphology import label

from keras.models import Model, load_model
from keras.layers import Input
from keras.layers.core import Dropout, Lambda
from keras.layers.convolutional import Conv2D, Conv2DTranspose
from keras.layers.pooling import MaxPooling2D
from keras.layers.merge import concatenate
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras import backend as K
import tensorflow as tf

# Set some parameters
IMG_WIDTH = 128
IMG_HEIGHT = 128
IMG_CHANNELS = 3
TRAIN_PATH = '../input/stage1_train/'
TEST_PATH = '../input/stage1_test/'

warnings.filterwarnings('ignore', category=UserWarning, module='skimage')
seed = 42
random.seed = seed
np.random.seed = seed
```
```python
# Get train and test IDs
train_ids = next(os.walk(TRAIN_PATH))[1]
test_ids = next(os.walk(TEST_PATH))[1]
```
```python
# Get and resize train images and masks
X_train = np.zeros((len(train_ids), IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), dtype=np.uint8)
Y_train = np.zeros((len(train_ids), IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.bool)
print('Getting and resizing train images and masks ... ')
sys.stdout.flush()
for n, id_ in tqdm(enumerate(train_ids), total=len(train_ids)):
    path = TRAIN_PATH + id_
    img = imread(path + '/images/' + id_ + '.png')[:,:,:IMG_CHANNELS]
    img = resize(img, (IMG_HEIGHT, IMG_WIDTH), mode='constant', preserve_range=True)
    X_train[n] = img
    mask = np.zeros((IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.bool)
    for mask_file in next(os.walk(path + '/masks/'))[2]:
        mask_ = imread(path + '/masks/' + mask_file)
        mask_ = np.expand_dims(resize(mask_, (IMG_HEIGHT, IMG_WIDTH), mode='constant', 
                                      preserve_range=True), axis=-1)
        mask = np.maximum(mask, mask_)
    Y_train[n] = mask
# Get and resize test images
X_test = np.zeros((len(test_ids), IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), dtype=np.uint8)
sizes_test = []
print('Getting and resizing test images ... ')
sys.stdout.flush()
for n, id_ in tqdm(enumerate(test_ids), total=len(test_ids)):
    path = TEST_PATH + id_
    img = imread(path + '/images/' + id_ + '.png')[:,:,:IMG_CHANNELS]
    sizes_test.append([img.shape[0], img.shape[1]])
    img = resize(img, (IMG_HEIGHT, IMG_WIDTH), mode='constant', preserve_range=True)
    X_test[n] = img

print('Done!')
```  
![image](https://user-images.githubusercontent.com/44466793/55523675-2de46680-56c5-11e9-950b-301598ff5afa.png)  
```python
# Check if training data looks all right
ix = random.randint(0, len(train_ids))
imshow(X_train[ix])
plt.show()
imshow(np.squeeze(Y_train[ix]))
plt.show()
```  
![image](https://user-images.githubusercontent.com/44466793/55523720-540a0680-56c5-11e9-86fe-903979b43b06.png)  
```python
# Define IoU metric
def mean_iou(y_true, y_pred):
    prec = []
    for t in np.arange(0.5, 1.0, 0.05):
        y_pred_ = tf.to_int32(y_pred > t)
        score, up_opt = tf.metrics.mean_iou(y_true, y_pred_, 2)
        K.get_session().run(tf.local_variables_initializer())
        with tf.control_dependencies([up_opt]):
            score = tf.identity(score)
        prec.append(score)
    return K.mean(K.stack(prec), axis=0)
```
```python
# Build U-Net model
inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
s = Lambda(lambda x: x / 255) (inputs)

c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (s)
c1 = Dropout(0.1) (c1)
c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c1)
p1 = MaxPooling2D((2, 2)) (c1)

c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p1)
c2 = Dropout(0.1) (c2)
c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c2)
p2 = MaxPooling2D((2, 2)) (c2)

c3 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p2)
c3 = Dropout(0.2) (c3)
c3 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c3)
p3 = MaxPooling2D((2, 2)) (c3)

c4 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p3)
c4 = Dropout(0.2) (c4)
c4 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c4)
p4 = MaxPooling2D(pool_size=(2, 2)) (c4)

c5 = Conv2D(256, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p4)
c5 = Dropout(0.3) (c5)
c5 = Conv2D(256, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c5)
u6 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same') (c5)
u6 = concatenate([u6, c4])
c6 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u6)
c6 = Dropout(0.2) (c6)
c6 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c6)

u7 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same') (c6)
u7 = concatenate([u7, c3])
c7 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u7)
c7 = Dropout(0.2) (c7)
c7 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c7)

u8 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same') (c7)
u8 = concatenate([u8, c2])
c8 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u8)
c8 = Dropout(0.1) (c8)
c8 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c8)

u9 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same') (c8)
u9 = concatenate([u9, c1], axis=3)
c9 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u9)
c9 = Dropout(0.1) (c9)
c9 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c9)

outputs = Conv2D(1, (1, 1), activation='sigmoid') (c9)

model = Model(inputs=[inputs], outputs=[outputs])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[mean_iou])
model.summary()
```

Layer (type)        |            Output Shape  |       Param #  |   Connected to                     
---- | ---- | ---- | ---- 
input_1 (InputLayer)    |        (None, 128, 128, 3) | 0          |   
lambda_1 (Lambda)    |           (None, 128, 128, 3) | 0     |      input_1[0][0]                    
conv2d_1 (Conv2D)         |      (None, 128, 128, 16) | 448   |      lambda_1[0][0]
dropout_1 (Dropout)       |      (None, 128, 128, 16)| 0  |         conv2d_1[0][0]                   
conv2d_2 (Conv2D)          |     (None, 128, 128, 16) |2320     |   dropout_1[0][0]                  
max_pooling2d_1 (MaxPooling2D) | (None, 64, 64, 16)  | 0         |  conv2d_2[0][0]                   
conv2d_3 (Conv2D)              | (None, 64, 64, 32)  | 4640       | max_pooling2d_1[0][0]          
dropout_2 (Dropout)            | (None, 64, 64, 32)  | 0           |conv2d_3[0][0]                   
conv2d_4 (Conv2D)              | (None, 64, 64, 32)  | 9248     |   dropout_2[0][0]                  
max_pooling2d_2 (MaxPooling2D) | (None, 32, 32, 32)  | 0       |    conv2d_4[0][0]                   
conv2d_5 (Conv2D)               |(None, 32, 32, 64)  | 18496    |   max_pooling2d_2[0][0]            
dropout_3 (Dropout)            | (None, 32, 32, 64)  | 0         |  conv2d_5[0][0]                   
conv2d_6 (Conv2D)             |  (None, 32, 32, 64)  | 36928      | dropout_3[0][0]                  
max_pooling2d_3 (MaxPooling2D)|  (None, 16, 16, 64)  | 0         |  conv2d_6[0][0]                   
conv2d_7 (Conv2D)             |  (None, 16, 16, 128) | 73856    |   max_pooling2d_3[0][0]            
dropout_4 (Dropout)           |  (None, 16, 16, 128)  |0        |   conv2d_7[0][0]                   
conv2d_8 (Conv2D)              | (None, 16, 16, 128)  |147584   |   dropout_4[0][0]                  
max_pooling2d_4 (MaxPooling2D)  |(None, 8, 8, 128)   | 0        |   conv2d_8[0][0]                   
conv2d_9 (Conv2D)              | (None, 8, 8, 256)   | 295168   |   max_pooling2d_4[0][0]            
dropout_5 (Dropout)           |  (None, 8, 8, 256)   | 0        |   conv2d_9[0][0]                   
conv2d_10 (Conv2D)             | (None, 8, 8, 256)   | 590080   |   dropout_5[0][0]                  
conv2d_transpose_1 (Conv2DTrans |(None, 16, 16, 128) | 131200   |   conv2d_10[0][0]                  
concatenate_1 (Concatenate)    | (None, 16, 16, 256) | 0       |    conv2d_transpose_1[0][0] conv2d_8[0][0]                   
conv2d_11 (Conv2D)       |       (None, 16, 16, 128) | 295040  |    concatenate_1[0][0]              
dropout_6 (Dropout)       |      (None, 16, 16, 128) | 0       |    conv2d_11[0][0]                  
conv2d_12 (Conv2D)         |     (None, 16, 16, 128) | 147584  |    dropout_6[0][0]                  
conv2d_transpose_2| (Conv2DTrans| (None, 32, 32, 64)  | 32832   |    conv2d_12[0][0]                  
concatenate_2 (Concatenate)   |  (None, 32, 32, 128) | 0      |     conv2d_transpose_2[0][0] conv2d_6[0][0]                   
conv2d_13 (Conv2D)         |     (None, 32, 32, 64)  | 73792  |     concatenate_2[0][0]              
dropout_7 (Dropout)         |    (None, 32, 32, 64)   |0       |    conv2d_13[0][0]                  
conv2d_14 (Conv2D)           |   (None, 32, 32, 64)  | 36928    |   dropout_7[0][0]                  
conv2d_transpose_3 (Conv2DTrans)| (None, 64, 64, 32)  | 8224     |   conv2d_14[0][0]                  
concatenate_3 (Concatenate)    | (None, 64, 64, 64)  | 0     |      conv2d_transpose_3[0][0] conv2d_4[0][0]                   
conv2d_15 (Conv2D)      |        (None, 64, 64, 32)  | 18464  |     concatenate_3[0][0]              
dropout_8 (Dropout)      |       (None, 64, 64, 32)  | 0       |    conv2d_15[0][0]                  
conv2d_16 (Conv2D)        |      (None, 64, 64, 32)  | 9248     |   dropout_8[0][0]                  
conv2d_transpose_4 (Conv2DTrans)| (None, 128, 128, 16)| 2064 |       conv2d_16[0][0]                  
concatenate_4 (Concatenate)   |  (None, 128, 128, 32)| 0      |     conv2d_transpose_4[0][0] conv2d_2[0][0]                   
conv2d_17 (Conv2D)      |        (None, 128, 128, 16)| 4624    |    concatenate_4[0][0]              
dropout_9 (Dropout)      |       (None, 128, 128, 16)| 0        |   conv2d_17[0][0]                  
conv2d_18 (Conv2D)        |      (None, 128, 128, 16) |2320      |  dropout_9[0][0]                  
conv2d_19 (Conv2D)         |     (None, 128, 128, 1) | 17      |    conv2d_18[0][0]                  

Total params: 1,941,105  
Trainable params: 1,941,105  
Non-trainable params: 0  

```python
# Fit model
earlystopper = EarlyStopping(patience=5, verbose=1)
checkpointer = ModelCheckpoint('model-dsbowl2018-1.h5', verbose=1, save_best_only=True)
results = model.fit(X_train, Y_train, validation_split=0.1, batch_size=16, epochs=50, 
                    callbacks=[earlystopper, checkpointer])
```
![image](https://user-images.githubusercontent.com/44466793/55606382-885bf080-57b3-11e9-8241-b2b404a1d7ed.png)  
```python
# Predict on train, val and test
model = load_model('model-dsbowl2018-1.h5', custom_objects={'mean_iou': mean_iou})
preds_train = model.predict(X_train[:int(X_train.shape[0]*0.9)], verbose=1)
preds_val = model.predict(X_train[int(X_train.shape[0]*0.9):], verbose=1)
preds_test = model.predict(X_test, verbose=1)

# Threshold predictions
preds_train_t = (preds_train > 0.5).astype(np.uint8)
preds_val_t = (preds_val > 0.5).astype(np.uint8)
preds_test_t = (preds_test > 0.5).astype(np.uint8)

# Create list of upsampled test masks
preds_test_upsampled = []
for i in range(len(preds_test)):
    preds_test_upsampled.append(resize(np.squeeze(preds_test[i]), 
                                       (sizes_test[i][0], sizes_test[i][1]), 
                                       mode='constant', preserve_range=True))
```
![image](https://user-images.githubusercontent.com/44466793/55606411-9f024780-57b3-11e9-8afc-9ec3ec1736d0.png)  
```python 
# Perform a sanity check on some random training samples
ix = random.randint(0, len(preds_train_t))
imshow(X_train[ix])
plt.show()
imshow(np.squeeze(Y_train[ix]))
plt.show()
imshow(np.squeeze(preds_train_t[ix]))
plt.show()
```
![image](https://user-images.githubusercontent.com/44466793/55606443-bfca9d00-57b3-11e9-8d4b-e6f69db8ae3a.png)
```python
# Perform a sanity check on some random validation samples
ix = random.randint(0, len(preds_val_t))
imshow(X_train[int(X_train.shape[0]*0.9):][ix])
plt.show()
imshow(np.squeeze(Y_train[int(Y_train.shape[0]*0.9):][ix]))
plt.show()
imshow(np.squeeze(preds_val_t[ix]))
plt.show()
```
![image](https://user-images.githubusercontent.com/44466793/55606475-df61c580-57b3-11e9-951b-1457d35b5538.png)

