Bidirectional LSTM Text Generator using TensorFlow
Project Overview

This project implements a Deep Learning based Text Generation Model using TensorFlow and Keras.
The model learns patterns from a text dataset and generates new words based on a given seed text.

It uses Bidirectional LSTM layers to understand both past and future context in text sequences, improving prediction accuracy.

The system reads a dataset from a TXT file, trains a neural network, and generates new text sequences automatically.

Features

Text dataset loading from .txt file

Automatic tokenization and sequence generation

Bidirectional LSTM architecture

Training visualization using Matplotlib

Next word prediction / text generation

Technologies Used

Python

TensorFlow

Keras

NumPy

Matplotlib

Natural Language Processing (NLP)

Project Workflow

The project follows these steps:

Load text dataset

Tokenize words

Create n-gram sequences

Pad sequences to equal length

Build Bidirectional LSTM model

Train the model

Plot training loss

Generate new text from a seed sentence

Model Architecture

The neural network contains the following layers:

Layer	Description
Embedding	Converts words into dense vector representations
Bidirectional LSTM (64)	Captures context from both directions
Bidirectional LSTM (32)	Learns deeper sequence relationships
Dense (Softmax)	Predicts next word probability
Hyperparameters
Parameter	Value
Embedding Dimension	64
LSTM Units	64, 32
Epochs	20
Loss Function	Categorical Crossentropy
Optimizer	Adam
Dataset Format

The dataset should be a text file named:

dataset.txt

Each line should contain a sentence.

Example:

artificial intelligence is transforming the world
machine learning is a part of artificial intelligence
deep learning uses neural networks
data science helps extract insights
Installation

Install required libraries:

pip install tensorflow numpy matplotlib
Running the Project

Run the Python script:

python text_generator.py

The program will:

Load the dataset

Train the LSTM model

Plot training loss

Generate text

Example Output

Input seed text:

artificial intelligence

Generated output:

artificial intelligence is transforming the world

(The output will vary depending on the training dataset.)

Training Visualization

The project plots training loss vs epochs using Matplotlib to observe model learning.

Code Structure
project-folder
│
├── dataset.txt
├── text_generator.py
└── README.md
Applications

This model can be used for:

Chatbot response generation

Auto-complete systems

Story generation

Poetry generation

NLP research projects

Future Improvements

Possible improvements for the project:

Add Dropout layers to reduce overfitting

Use larger datasets for better language modeling

Implement Beam Search text generation

Replace LSTM with Transformer models (GPT, BERT)

Deploy as a web application using Flask or FastAPI