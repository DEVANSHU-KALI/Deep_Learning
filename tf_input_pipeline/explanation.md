## what is TF Input Pipeline
- In simple words that means, we are going to build a piece of code which will take data, do all the preprocessing and pass that to the model by itself.
- Till now all the process of data loading, preprocessing and passing that to the model and evaluating is done by ourself, now its time to automate that process without have to work by ourself.
- the process is called **ETL** (**E**xtract, **T**ransform, **L**oad)
#### Benefits:
- you are handle large datasets by streaming them from disk using batching.
- apply all the transformations to make the datasets ready for training.
- reduce human work.

> for more information go to [www.tensorflow.org/guide/data](https://www.tensorflow.org/guide/data)

Now lets work on some coding.

TF pipeline is nothing but making the whole process of loading, transforming and other preprocess stuff into one block of code instead of having we doing that, and Tensorflow is also providing some functions to do that.

This just doesn't end here, it also have a way to optimize the pipeline, so lets discuss some about it.

### optimizing the pipeline. [reference](https://www.tensorflow.org/guide/data_performance)
- Generally in the default stage of the pipeline, without optimization, what will happen is, **for every epoch** the process is going to open the dataset folder, fetch the data, map the data, and train, where training is only what we want to do for that same dataset.
- when it comes to do that same opening, reding and mapping for every epoch, we are just wasting the time. as the dataset is same, don't you think why always open it for every epoch, instead of open it once and just training continusly. 
- thats what optimzation can to, go through the webpage to get more information about that. 
- there are certain set of functions and methods to optimize the process. 