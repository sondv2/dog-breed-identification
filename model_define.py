import efficientnet.keras as efn
from keras import applications
from keras.layers import Dense, BatchNormalization, Activation, Conv2D, MaxPooling2D, Dropout, \
    GlobalAveragePooling2D, MaxPool2D, Flatten, ZeroPadding2D
from keras.models import Sequential
from config import n_class
def freeze_layers(model, pos=10):
    for layer in model.layers[:pos]:
        layer.trainable = False

def model_customize(inputshape):
    model = Sequential()

    model.add(ZeroPadding2D((1, 1), input_shape=inputshape))
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu'))
    model.add(ZeroPadding2D(padding=(1, 1)))
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    model.add(Flatten())

    model.add(Dense(n_class, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def model_define(modeltype, inputshape):

    if modeltype == 'customize':
        model = model_customize(inputshape)
        print('Model: define !')
    elif modeltype == 'EfficientNetB3':
        model = efn.EfficientNetB3(include_top=False, weights='imagenet', input_tensor=None, input_shape=inputshape, pooling=None)
        freeze_layers(model)
        print('Model: EfficientNetB3, weights loaded!')
    elif modeltype == 'ResNet50':
        model = applications.ResNet50(include_top=False, weights='imagenet', pooling='avg')
        freeze_layers(model)
        print('Model: ResNet50, weights loaded!')
    elif modeltype == 'ResNet152':
        model = applications.ResNet152(include_top=False, weights='imagenet', input_shape=inputshape, pooling='avg')
        freeze_layers(model)
        print('Model: ResNet152, weights loaded!')
    elif modeltype == 'ResNet101':
        model = applications.ResNet101(include_top=False, weights='imagenet', input_shape=inputshape, pooling='avg')
        freeze_layers(model)
        print('Model: ResNet101, weights loaded!')
    elif modeltype == 'Xception':
        model = applications.Xception(include_top=False, weights='imagenet', input_tensor=None, input_shape=inputshape, pooling=None)
        freeze_layers(model)
        print('Model: Xception, weights loaded!')
    else:
        pass

    return model
