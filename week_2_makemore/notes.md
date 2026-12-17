# Negative log-likelihood
When the model becomes more accurate, then the probabilities will approach 1. When log is taken we get 0 which shows us that minimising NLL will give us a better model.

# Imp of :- keep_dim=True 
#  We are using keepdims because it will retains it dim as (27,1) but if we didn't apply it means it will give us
#(27,) which will be interpreted in broadcasting operation as (1,27) as it aligns from right which will extend the row down instead extending column right
IMP Broadcast rules
 *Compare it from right ,i.e. (27,) make it (1,27)
 * If we have different dimensions add 1 on left side to match it  5x3x4X2 and 4x2 make the second one like 1x1x4x2
 * Dimensional comparison 1.either it should be equal
                                  2.or either one of them should be one
 3x4x5x2
 1x4x1x2 is valid as the above rule is satisfied


# counting~nn
Counting model gets the counts and takes its probability(It takes the lowest NLL). Whereas in nn, we randomly assign the log-counts and optimize it for a better result. Ultimately, we approximately reach the same value.

# Cost of regularisation
It does not let the loss to come near 2.541. It will always stay above 2.541.