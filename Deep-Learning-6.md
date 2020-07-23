Program 1:

Add one more hidden layer to autoencoder.

Program Description:

1. The source code for the above program has been provided, it consists of one encoding layer and one decoding layer.
2. we need to add hidden layers in both the encoding layer and decoding layer.
3. this is our input placeholder
4. encoded" is the encoded representation of the input
5. "decoded" is the lossy reconstruction of the input
6.this model maps an input to its reconstruction
7. First, we'll configure our model to use a per-pixel binary cross-entropy loss and the Adam optimizer.
8. We will normalize all values between 0 and 1 and we will flatten the 28x28 images into vectors of size 784.
9. Then we visualize the data using matplot library.

Program / Source Code:

from keras.callbacks import EarlyStopping
from keras.layers import Input, Dense
from keras.models import Model
## load the libraries
from keras.layers import Dense, Input, Conv2D, LSTM, MaxPool2D, UpSampling2D
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping
from keras.utils import to_categorical
from numpy import argmax, array_equal
import matplotlib.pyplot as plt
from keras.models import Model

from random import randint
import pandas as pd
import numpy as np
# this is the size of our encoded representations
encoding_dim = 32  # 32 floats -> compression of factor 24.5, assuming the input is 784 floats

# this is our input placeholder

## input layer
input_layer = Input(shape=(784,))

## encoding architecture
encoded = Dense(encoding_dim, activation='relu')(input_layer)
encode_layer1 = Dense(1500, activation='relu')(encoded)
encode_layer2 = Dense(1000, activation='relu')(encode_layer1)




## decoding architecture
decoded = Dense(784, activation='sigmoid')(encode_layer2)
decode_layer1 = Dense(1000, activation='relu')(decoded)
decode_layer2 = Dense(1500, activation='relu')(decode_layer1)

## output layer
output_layer  = Dense(784)(decode_layer2)

model = Model(input_layer, output_layer)



# this model maps an input to its encoded representation
model.compile(optimizer='adadelta', loss='binary_crossentropy')
from keras.datasets import mnist, fashion_mnist
import numpy as np
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

model.fit(x_train, x_train,
                epochs=10,
                batch_size=256,
                shuffle=True,
                validation_data=(x_test, x_test))

preds = model.predict(x_test)

f, ax = plt.subplots(1,5)
f.set_size_inches(80, 40)
for i in range(5):
    ax[i].imshow(x_test[i].reshape(28, 28))
plt.show()
f, ax = plt.subplots(1,5)
f.set_size_inches(80, 40)
for i in range(5):
    ax[i].imshow(preds[i].reshape(28, 28))
plt.show()

Output:

Model: "model_11"
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
input_11 (InputLayer)        (None, 784)               0         
_________________________________________________________________
dense_71 (Dense)             (None, 1500)              1177500   
_________________________________________________________________
dense_72 (Dense)             (None, 1000)              1501000   
_________________________________________________________________
dense_73 (Dense)             (None, 500)               500500    
_________________________________________________________________
dense_74 (Dense)             (None, 10)                5010      
_________________________________________________________________
dense_75 (Dense)             (None, 500)               5500      
_________________________________________________________________
dense_76 (Dense)             (None, 1000)              501000    
_________________________________________________________________
dense_77 (Dense)             (None, 1500)              1501500   
_________________________________________________________________
dense_78 (Dense)             (None, 784)               1176784   
=================================================================
Total params: 6,368,794
Trainable params: 6,368,794
Non-trainable params: 0
_________________________________________________________________
Train on 60000 samples, validate on 10000 samples
Epoch 1/10
60000/60000 [==============================] - 28s 470us/step - loss: 0.0914 - accuracy: 0.0018 - val_loss: 0.0684 - val_accuracy: 0.0018
Epoch 2/10
60000/60000 [==============================] - 28s 461us/step - loss: 0.0556 - accuracy: 0.0030 - val_loss: 0.0436 - val_accuracy: 0.0130
Epoch 3/10
60000/60000 [==============================] - 28s 461us/step - loss: 0.0402 - accuracy: 0.0100 - val_loss: 0.0370 - val_accuracy: 0.0060
Epoch 4/10
60000/60000 [==============================] - 28s 464us/step - loss: 0.0359 - accuracy: 0.0085 - val_loss: 0.0335 - val_accuracy: 0.0094
Epoch 5/10
60000/60000 [==============================] - 28s 461us/step - loss: 0.0315 - accuracy: 0.0148 - val_loss: 0.0286 - val_accuracy: 0.0141
Epoch 6/10
60000/60000 [==============================] - 28s 460us/step - loss: 0.0277 - accuracy: 0.0171 - val_loss: 0.0267 - val_accuracy: 0.0162
Epoch 7/10
60000/60000 [==============================] - 28s 461us/step - loss: 0.0257 - accuracy: 0.0172 - val_loss: 0.0248 - val_accuracy: 0.0175
Epoch 8/10
60000/60000 [==============================] - 28s 467us/step - loss: 0.0241 - accuracy: 0.0170 - val_loss: 0.0240 - val_accuracy: 0.0172
Epoch 9/10
60000/60000 [==============================] - 28s 462us/step - loss: 0.0232 - accuracy: 0.0165 - val_loss: 0.0223 - val_accuracy: 0.0155
Epoch 10/10
60000/60000 [==============================] - 28s 463us/step - loss: 0.0220 - accuracy: 0.0177 - val_loss: 0.0219 - val_accuracy: 0.0161

Program 2:

Do the prediction on the test data and then visualize one of the reconstructed version of that test data. Also, visualize the same test data before reconstruction using Matplotlib

Program Description 

1. The source code for the above program has been provided, it consists of one encoding layer and one decoding layer.
2. we need to add hidden layers in both the encoding layer and decoding layer.
3. this is our input placeholder
4. encoded" is the encoded representation of the input
5. "decoded" is the lossy reconstruction of the input
6.this model maps an input to its reconstruction
7. First, we'll configure our model to use a per-pixel binary crossentropy loss, and the Adam optimizer.
8. We will normalize all values between 0 and 1 and we will flatten the 28x28 images into vectors of size 784.
9. Then we visualize the data using matplot library.
10. To check the model we predict the image from the dataset and check the original image and match the output.

Program/ Source Code:

from keras.callbacks import EarlyStopping
from keras.layers import Input, Dense
from keras.models import Model
## load the libraries
from keras.layers import Dense, Input, Conv2D, LSTM, MaxPool2D, UpSampling2D
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping
from keras.utils import to_categorical
from numpy import argmax, array_equal
import matplotlib.pyplot as plt
from keras.models import Model

from random import randint
import pandas as pd
import numpy as np
# this is the size of our encoded representations
encoding_dim = 32  # 32 floats -> compression of factor 24.5, assuming the input is 784 floats

# this is our input placeholder

## input layer
input_layer = Input(shape=(784,))

## encoding architecture
encoded = Dense(encoding_dim, activation='relu')(input_layer)
encode_layer1 = Dense(1500, activation='relu')(encoded)
encode_layer2 = Dense(1000, activation='relu')(encode_layer1)




## decoding architecture
decoded = Dense(784, activation='sigmoid')(encode_layer2)
decode_layer1 = Dense(1000, activation='relu')(decoded)
decode_layer2 = Dense(1500, activation='relu')(decode_layer1)

## output layer
output_layer  = Dense(784)(decode_layer2)

model = Model(input_layer, output_layer)



# this model maps an input to its encoded representation
model.compile(optimizer='adadelta', loss='binary_crossentropy')
from keras.datasets import mnist, fashion_mnist
import numpy as np
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

model.fit(x_train, x_train,
                epochs=10,
                batch_size=256,
                shuffle=True,
                validation_data=(x_test, x_test))

preds = model.predict(x_test)

f, ax = plt.subplots(1,5)
f.set_size_inches(80, 40)
for i in range(5):
    ax[i].imshow(x_test[i].reshape(28, 28))
plt.show()
f, ax = plt.subplots(1,5)
f.set_size_inches(80, 40)
for i in range(5):
    ax[i].imshow(preds[i].reshape(28, 28))
plt.show()

Output:

10000/10000 [==============================] - 4s 425us/step
____________________________________________________________________________________________________
Test Loss and Accuracy
results  [0.021901677650213242, 0.016100000590085983]

The graphs have been uploaded in github repository.

Program 3: 

Repeat the question 2 on the denoisening autoencoder

Program Description:


1. The source code for the above program has been provided, it consists of one encoding layer and one decoding layer.
2. we need to add hidden layers in both the encoding layer and decoding layer.
3. this is our input placeholder
4. encoded" is the encoded representation of the input
5. "decoded" is the lossy reconstruction of the input
6.this model maps an input to its reconstruction
7. First, we'll configure our model to use a per-pixel binary crossentropy loss, and the Adam optimizer.
8. We will normalize all values between 0 and 1 and we will flatten the 28x28 images into vectors of size 784.
9. Then we visualize the data using matplot library.
10. To check the model we predict the image from the dataset and check the original image and match the output.
11. The next step is to feed a noisy data to the model:
12. Noise factor controls the noisiness of images.
13. We then compare the noisy image and the image without noise using predict.model.

Program/ Source Code:

from keras.callbacks import EarlyStopping
from keras.layers import Input, Dense
from keras.models import Model
## load the libraries
from keras.layers import Dense, Input, Conv2D, LSTM, MaxPool2D, UpSampling2D
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping
from keras.utils import to_categorical
from numpy import argmax, array_equal
import matplotlib.pyplot as plt
from keras.models import Model

from random import randint
import pandas as pd
import numpy as np
# this is the size of our encoded representations
encoding_dim = 32  # 32 floats -> compression of factor 24.5, assuming the input is 784 floats

# this is our input placeholder

## input layer
input_layer = Input(shape=(784,))

## encoding architecture
encoded = Dense(encoding_dim, activation='relu')(input_layer)
encode_layer1 = Dense(1500, activation='relu')(encoded)
encode_layer2 = Dense(1000, activation='relu')(encode_layer1)




## decoding architecture
decoded = Dense(784, activation='sigmoid')(encode_layer2)
decode_layer1 = Dense(1000, activation='relu')(decoded)
decode_layer2 = Dense(1500, activation='relu')(decode_layer1)

## output layer
output_layer  = Dense(784)(decode_layer2)

model = Model(input_layer, output_layer)



# this model maps an input to its encoded representation
model.compile(optimizer='adadelta', loss='binary_crossentropy')
from keras.datasets import mnist, fashion_mnist
import numpy as np
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

model.fit(x_train, x_train,
                epochs=5,
                batch_size=256,
                shuffle=True,
                validation_data=(x_test, x_test))

preds = model.predict(x_test)


#introducing noise
noise_factor = 0.5
x_train_noisy = x_train + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=x_train.shape)
x_test_noisy = x_test + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=x_test.shape)

model.fit(x_train_noisy, x_train,
                epochs=10,
                batch_size=256,
                shuffle=True,
                validation_data=(x_test_noisy, x_test_noisy))

preds_noisy = model.predict(x_test_noisy)

f, ax = plt.subplots(1,5)
f.set_size_inches(80, 40)
for i in range(5):
    ax[i].imshow(x_test_noisy[i].reshape(28, 28))
plt.show()
f, ax = plt.subplots(1,5)
f.set_size_inches(80, 40)
for i in range(5):
    ax[i].imshow(preds_noisy[i].reshape(28, 28))
plt.show()
model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['acc'])
history = model.fit(x_train,y_train, epochs=5, verbose=True, validation_data=(x_test,y_test), batch_size=256)

Output:

The images obtained have been uploaded in the repository along with the screenshots.

Program 4: 

Plot loss and accuracy using the history object


1. The source code for the above program has been provided, it consists of one encoding layer and one decoding layer.
2. we need to add hidden layers in both the encoding layer and decoding layer.
3. this is our input placeholder
4. encoded" is the encoded representation of the input
5. "decoded" is the lossy reconstruction of the input
6.this model maps an input to its reconstruction
7. First, we'll configure our model to use a per-pixel binary crossentropy loss, and the Adam optimizer.
8. We will normalize all values between 0 and 1 and we will flatten the 28x28 images into vectors of size 784.
9. Then we visualize the data using matplot library.
10. To check the model we predict the image from the dataset and check the original image and match the output.
11. We use the history object to plot the loss and accuracy of the model using matplot library.

Program/ SOurce Code:

from keras.callbacks import EarlyStopping
from keras.layers import Input, Dense
from keras.models import Model
## load the libraries
from keras.layers import Dense, Input, Conv2D, LSTM, MaxPool2D, UpSampling2D
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping
from keras.utils import to_categorical
from numpy import argmax, array_equal
import matplotlib.pyplot as plt
from keras.models import Model

from random import randint
import pandas as pd
import numpy as np
# this is the size of our encoded representations
encoding_dim = 32  # 32 floats -> compression of factor 24.5, assuming the input is 784 floats

# this is our input placeholder

## input layer
input_layer = Input(shape=(784,))

## encoding architecture
encoded = Dense(encoding_dim, activation='relu')(input_layer)
encode_layer1 = Dense(1500, activation='relu')(encoded)
encode_layer2 = Dense(1000, activation='relu')(encode_layer1)




## decoding architecture
decoded = Dense(784, activation='sigmoid')(encode_layer2)
decode_layer1 = Dense(1000, activation='relu')(decoded)
decode_layer2 = Dense(1500, activation='relu')(decode_layer1)

## output layer
output_layer  = Dense(784)(decode_layer2)

model = Model(input_layer, output_layer)



# this model maps an input to its encoded representation
model.compile(optimizer='adadelta', loss='binary_crossentropy')
from keras.datasets import mnist, fashion_mnist
import numpy as np
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

history = model.fit(x_train, x_train,
                epochs=10,
                batch_size=256,
                shuffle=True,
                validation_data=(x_test, x_test))

preds = model.predict(x_test)



results = model.evaluate(x_test, x_test)
print("_"*100)
print("Test Loss and Accuracy")
print("results ", results)
history_dict = history.history
history_dict.keys()

# VALIDATION LOSS curves

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Model Loss")
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(['Train', 'Test'])
plt.show()
# VALIDATION ACCURACY curves



plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title("Model Accuracy")
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Test'])
plt.show()

Output:

10000/10000 [==============================] - 4s 425us/step
____________________________________________________________________________________________________
Test Loss and Accuracy
results  [0.021901677650213242, 0.016100000590085983]

The accuracy and loss graphs have been uploaded.