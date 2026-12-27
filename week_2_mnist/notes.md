# 1 Epoch
Epoch is the number of complete analysis(every data is checked) of the dataset when we carry it in batches.
# 2 Test set 
Test set is not used for training the dataset as from this set we can find a good measure of accuracy of the model as the model doesn't know the data of this set.
# 3 Logits
We have to pass logits to crossentropy as it will apply softmax operation and if we pass probs it will do it twice. And also in the evaluation function it does require the maximum probability which will give the same as logits so there is no problem in using logits.
# 4 Starting loss
The loss should start from 2.3 as it should not start confidentally wrong. So, it is better to start a uniform distribution ,i.e. , -log(1/10)=2.3