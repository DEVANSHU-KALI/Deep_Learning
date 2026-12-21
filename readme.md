This whole repo is going to teach **Deep Learning** even if you don't have very good knowledge about math but you need to have knowledge about `Machine Learning` and `data preprocessing` which are included in my Machine_learning_course [repo](https://github.com/DEVANSHU-KALI/machine_leaning_course "visit my github for ML ") 

The folder structure might be a bit clumsy here but here is the exact path to follow:
1) math: [folder](mathematics_of_DL "go to")
    - go through all the files in there to understand that basic math of **DL**
    - try to just understand whats happening there as its not needed to remmeber everything.
    - first complete all the other files except [gradient_descent](../deep_learning_course/mathematics_of_DL/gradient_descent), then come to this at the end, as gradient desenct needs some basic info about loss and derivatives.
2) core concepts: [file](basics_of_dl "checkout this file")
    - these files gives you a basic understanding and some codes about basics of deep learing.
3) Neural network: [folder](nn_scratch). 
    - a scratch code which gives a base understanding about what runs under a network. here we dont use any libraries to build a network and also compare it with network built using libraries
4) getting our first coding work. [predicting numbers](predicting_numbers).
    - this file covers the code of neural network build to predict hand written digits.
5) activations functions: [folder](/concepts_of_dl/activation_functions).
    - part of network which needs to be understand and remembered.
6) second problem solving: [customer_churn_prediction](customer_churn_pred).
    - we are going to predict if a customer will be with us or exit using artificial neural network.
7) dropout regularization: [file](../deep_learning_course/concepts_of_dl/dropout_reg.ipynb)
    - one of the regularization technique used to prevent overfitting
8) handling imbalance data: [folder](handling_imb_data)
9) concept of computer vision: [folder](/computer_vision/cnn.ipynb)
10) data agumentation: [file](concepts_of_dl/data_agumentation.ipynb)
11) transfer learning: [file](/concepts_of_dl/transfer_leraning/code.ipynb)
12) understanding image classification, object detection and image segmentation [file](computer_vision/IC_OD_IS/explanation.md)
13) understanding object detection using yolo: [file](computer_vision/IC_OD_IS/yolo.ipynb)
14) understanding RNNs: [folder](RNN)
15) understanding word embeddings as its going to be a part of most rnns: [folder](word_embedding)
16) working around tensorflow input pipeline, as its is the main block of networks working with text data: [folder](tf_input_pipeline/)
17) BERT: [folder](BERT)
18) understanding quantization: [file](quantization). explanation lies here and the code lies in the [predicting numbers](predicting_numbers) folder, the same code with which we did classify the hand written digits, has a section in its very below, related to the quantization. and the files naming as **tflite** files and saved model folder are related to that execution process.
19) transformers: [folder](transformers) 