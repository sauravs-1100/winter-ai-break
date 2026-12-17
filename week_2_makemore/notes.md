# Negative log-likelihood
When the model becomes more accurate, then the probabilities will approach 1. When log is taken we get 0 which shows us that minimising NLL will give us a better model.

# Imp of :- keep_dim=True 
 We are using keepdims because it will retains it dim as (27,1) but if we didn't apply it means it will give us
(27,) which will be interpreted in broadcasting operation as (1,27) as it aligns from right which will extend the row down instead extending column right


# counting~nn
Counting model gets the counts and takes its probability(It takes the lowest NLL). Whereas in nn, we randomly assign the log-counts and optimize it for a better result. Ultimately, we approximately reach the same value.

# Cost of regularisation
It does not let the loss to come near 2.454. It will always stay above 2.454.