from keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Activation
from keras.models import Model
from keras.utils import multi_gpu_model
from keras.optimizers import SGD
from keras import regularizers

def fine_tune(base_model, n_class, multi_gpu_flag=False, gpus=1, method=0):

    if method == 0:
        base_model.layers.pop()
        x = base_model.layers[-1].output
        x = GlobalAveragePooling2D()(x)
        # x = Dense(1024, kernel_regularizer=regularizers.l2(0.05), activation='relu')(x)
        # # x = BatchNormalization()(x)
        # # x = Activation('relu')(x)
        # x = Dropout(0.3)(x)
        # x = Dense(512, activation='relu')(x)
        # x = Dropout(0.3)(x)
        # x = Dense(256, activation='relu')(x)
        # x = Dropout(0.3)(x)

        x = Dense(1024, kernel_regularizer=regularizers.l2(0.05))(x)
        x = Activation('relu')(x)
        x = Dropout(0.28)(x)

        x = Dense(1024, kernel_regularizer=regularizers.l2(0.05))(x)
        x = Activation('relu')(x)
        x = Dropout(0.28)(x)
        predictions = Dense(n_class, activation='softmax')(x)

        model = Model(inputs=base_model.input, outputs=predictions)

        model.compile(optimizer=SGD(lr=0.001, momentum=0.9), loss='categorical_crossentropy', metrics=['accuracy'])
        print('Model compiled!')
        if multi_gpu_flag:
            model = multi_gpu_model(model, gpus=gpus)
        return model
    else:
        return base_model
