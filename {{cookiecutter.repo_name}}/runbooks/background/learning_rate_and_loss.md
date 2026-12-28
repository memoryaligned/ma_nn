# Learning rate and loss

In neural network training, LR almost always stands for learning rate
(usually writting as $\eta$ or $\alpha$). It is not a component of the
loss funcdtion itself, but a hyperparameter that controls how big a step
the optimizer takes when updating model weights in response to the
gradient of the loss.

## How Learning Rate Connects to Loss

1. Compute loss: The forward pass produces predictions and a loss function
   measures how far those predictions are from the true targets.
2. Compute gradients: Backpropagation calculates how much a small change
   in each weight $w$ changes the loss $L$, giving the gradient
   $\frac{\partial L}{\partial w}$.
3. Update weights with LR: Gradient descent adjusts each weight in the
   direction that reduces loss:
   $w_{\text{new}} = w_{\text{old}} - \text{LR} \cdot \frac{\partial L}{\partial w}$$

## Why Learning Rate Matters

| Learning Rate  | Behavior During Training                 | Typical Failure Mode                                           |
+----------------+------------------------------------------+----------------------------------------------------------------+
| Too high       | Large jumps across the loss surface      | Loss oscillates, spikes or diverges (NaN)                      |
| Too low        | tiny, cautious steps along the gradient  | Training is very slow or gets stuck in poor local/flat regions |
| Well-tuned     | Smooth descent toward a low loss minimum | Fast convergence and strong generalization                     |

## Practical Notes

- Schedules and warmups: Modern training rarely keeps LR constant; common
  patterns include learning-rate warmup at the start and cosine decay or
  step decay later.
- Adaptive optimizers: Optimizers such as Adam or AdamW scale effective step
  sizes per parameter using running gradient statistics, though the base LR
  still sets the overall scale.
- Rare alternative meaning: In occasional shorthand or specific papers, "LR"
  can mean log-likelihood ratio or linear regression / logistic regression
  baseline, so check surrounding context if it appears next to a metric name
  rather than an optimizer or step size.
