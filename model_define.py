import efficientnet.keras as efn
from keras import applications
from keras.layers import Dense, BatchNormalization, Activation, Conv2D, MaxPooling2D, Dropout, \
    GlobalAveragePooling2D, MaxPool2D, Flatten
from keras.models import Sequential

def freeze_layers(model, pos=10):
    for layer in model.layers[:pos]:
        layer.trainable = False

def model_define(modeltype, inputshape):

    if modeltype == 'define':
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
    else:
        pass

    return model
