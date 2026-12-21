
## Part 0

Why can plausible text hide a broken cache?
> Text is just the output of the model genreated using cache or not. Just by seeing a text we wouldn't know if the text is properly generated using the cache or not.

Why compare logits on the same fixed continuation, rather than comparing two independently generated strings?
> We can see the 2 independently generated strings and see if they are equal. The generation of each token in those strings is based on the `select_next` function's multinomial function working on the probabilities from the logits. Diff logit sequence can possibly give the same output. Having same logits from both generator functions is mandatory to conclude that the cached one is right.

Why is torch.inference_mode() alone not the same as model.eval()?
> inference_mode is strict and faster and won't allow the variables to be later used for backprop. model.eval() shifts the part of the whole model's code logic inside. Eg: in batch norm, we will use the stored running mean & variance during inference, but during training, we'll calculate the mean&variance from the input batch and update running mean. Dropout need not work during the eval, but need to work during the training phase

Which of your tests would catch a position offset that restarts at 0? Which would catch the naive mask[:T_new, :S] slice?
> 