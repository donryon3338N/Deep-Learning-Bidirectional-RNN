import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional
from tensorflow.keras.models import Sequential

# ----------------------------
# Load Dataset from TXT File
# ----------------------------
with open("dataset.txt","r",encoding="utf-8") as f:
    data = f.read().splitlines()

print("Dataset Preview:")
for i,text in enumerate(data):
    print(i,text)

# ----------------------------
# Tokenization
# ----------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts(data)

total_words = len(tokenizer.word_index) + 1

# ----------------------------
# Create Sequences
# ----------------------------
input_sequences = []

for line in data:

    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1,len(token_list)):
        n_gram_seq = token_list[:i+1]
        input_sequences.append(n_gram_seq)

# Padding
max_len = max(len(x) for x in input_sequences)

input_sequences = np.array(
    pad_sequences(input_sequences,maxlen=max_len,padding='pre')
)

X = input_sequences[:,:-1]
y = input_sequences[:,-1]

y = tf.keras.utils.to_categorical(y,num_classes=total_words)

# ----------------------------
# Build Model
# ----------------------------
model = Sequential()

model.add(Embedding(total_words,64,input_length=max_len-1))

model.add(Bidirectional(LSTM(64,return_sequences=True)))

model.add(Bidirectional(LSTM(32)))

model.add(Dense(total_words,activation='softmax'))

model.compile(
loss='categorical_crossentropy',
optimizer='adam',
metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

# ----------------------------
# Train Model
# ----------------------------
history = model.fit(X,y,epochs=20,verbose=1)

# ----------------------------
# Plot Training Loss
# ----------------------------
plt.plot(history.history['loss'])
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

# ----------------------------
# Generate Text
# ----------------------------
def generate_text(seed_text,next_words):

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences([seed_text])[0]

        token_list = pad_sequences([token_list],maxlen=max_len-1,padding='pre')

        predicted = np.argmax(model.predict(token_list,verbose=0))

        output_word=""

        for word,index in tokenizer.word_index.items():
            if index == predicted:
                output_word=word
                break

        seed_text += " " + output_word

    return seed_text


print("\nGenerated Text:")
print(generate_text("artificial intelligence",5))