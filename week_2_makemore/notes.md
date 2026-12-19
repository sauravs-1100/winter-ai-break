# Negative log-likelihood
When the model becomes more accurate, then the probabilities will approach 1. When log is taken we get 0 which shows us that minimising NLL will give us a better model.

# Imp of :- keep_dim=True 
 We are using keepdims because it will retains it dim as (27,1) but if we didn't apply it means it will give us
(27,) which will be interpreted in broadcasting operation as (1,27) as it aligns from right which will extend the row down instead extending column right


# counting~nn
Counting model gets the counts and takes its probability(It takes the lowest NLL). Whereas in nn, we randomly assign the log-counts and optimize it for a better result. Ultimately, we approximately reach the same value.

# Cost of regularisation
It does not let the loss to come near 2.454. It will always stay above 2.454.

#Table
|Embedding size | Hidden size | Learning rate | Steps | Train loss| Dev loss|
| :---: | :---: | :---: | :---: | :---: | :---: |
|2|300|0.1|30000|2.5272|2.5306|
|10|200|0.1|30000|2.4195|2.4460|
|10|400|0.05|30000|2.2334|2.2987|
|10|400|0.05|60000|2.2232|2.3036|
The neural network can be improved by adding extra neurons in both embedded and hidden layer. And also increasing the steps with sufficient layer strength is also visible. But in the last case we observe overfitting.


# Qns
1. Embedding is preferred over one_hot encoding because it produces the same result but the one_hot produces an intermediate tensor to operate on , so it takes more space than required. And also embedding is a simple and far easier method to use. And the primary reason is that one_hot objects are equally spaced and have no similarity between the letters. But in embedding they learn from the datasets and make the similar letters a similar vector. In this embedding it can even produce the words it didn't encounter like 'den' inspired from 'dan'
2. Sometimes the model actually memorises the training set data and gives us a very less loss for the training dataset but when we evaluate it with dev dataset it doesn't perform well on dev set.like tr loss=2.2232 and dev loss=2.3036
3. cross_entropty is preferred because it doesn't waste memory for storing the interemediate tensors. And also it handles the problem of the higher value in the logits causing inf value by subracting the maximum as it doesn't change the probability