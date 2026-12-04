# Understand the Project Before Presenting It

This guide explains what the code is doing in ordinary language. You do not
need to memorise the implementation. You should be able to explain the decision
made at each stage and why it makes the research more honest.

## 1. What problem are we solving?

A mobile-money provider can receive more transactions than a fraud team can
manually investigate. The prototype gives each transaction a risk score and
uses that score to create a review queue.

It does **not** prove that fraud happened. It does **not** block a payment. The
decision it supports is only: “Which synthetic transactions should a human
review first?”

## 2. What is PaySim?

PaySim is a simulator-generated dataset. Each row represents a synthetic
mobile-money transaction. Important fields include:

- `step`: the simulated hour;
- `type`: for example `TRANSFER`, `CASH_OUT`, or `PAYMENT`;
- `amount`: the transaction value;
- `isFraud`: the synthetic answer used for evaluation; and
- `isFlaggedFraud`: an existing simple rule in the dataset.

The data are not Tanzanian customer records. Good results on PaySim do not prove
that the same model would work at a real bank or mobile-money provider.

## 3. Which information does the model see?

The first models use transaction type, amount and time-derived features. They do
not receive customer IDs, the existing fraud rule, or the four balance columns
the publisher warns can reveal the fraud outcome.

This matters because a model should learn from information available when the
transaction is scored, not from information that reveals the answer afterward.
Using answer-revealing information is called **data leakage**.

## 4. Why split by time?

The model learns from earlier transactions and is evaluated on later ones:

```text
training history → validation period → test period
```

Training teaches the model. Validation chooses the review threshold. Test data
measure what happens afterward. Randomly mixing early and late transactions
would make the experiment less like predicting future activity.

## 5. What are the three baselines?

- **Existing rule:** PaySim flags very large transfers. It is precise but finds
  very little of the synthetic fraud.
- **Logistic regression:** a simpler model that provides a useful reference.
- **XGBoost:** a tree-based model that can learn more complex patterns.

Both trained models receive the same eligible features and training examples.
Kumo is not included in the completed comparison yet.

## 6. What does “100 reviews per 10,000” mean?

Imagine 10,000 transactions arrive and the investigation team can initially
review only 100. On validation data, the project chooses the risk-score cutoff
that sends approximately the highest-risk 100 transactions to review.

That cutoff is then frozen and applied to later test transactions. If it sends
more or fewer than 100 later, the workload has changed even though the policy
did not. This is **review-workload drift**.

## 7. How do we judge the result?

- **Precision:** Of the transactions sent for review, how many are labelled
  fraud in PaySim?
- **Recall:** Of all PaySim fraud labels, how many did the review queue catch?
- **False positives:** Genuine synthetic transactions unnecessarily reviewed.
- **Missed fraud:** Synthetic fraud transactions not selected for review.
- **Average precision:** How well the model ranks rare fraud cases across many
  possible thresholds.

Accuracy is not the main result because almost every PaySim transaction is
genuine. Predicting “genuine” for everything would look accurate but be useless.

## 8. What did the first measured run show?

With a disclosed 500,000-row training sample, XGBoost ranked fraud better than
logistic regression in the recorded test period. The existing rule generated no
false positives there but found only seven of 1,252 synthetic fraud cases.

The validation-selected model thresholds were intended to create 100 alerts per
10,000. In the later test period they created approximately 152–158 alerts per
10,000. That difference motivated the rolling temporal backtest.

These numbers describe one synthetic experiment, not a real fraud system.

## 9. What does the rolling backtest add?

Instead of relying on one later period, the rolling backtest repeats this order
several times:

```text
all earlier history → next validation window → next test window
```

For every window it records precision, recall and actual review workload. This
shows whether the findings are reasonably stable or depend heavily on one time
period. It is secondary analysis and does not rewrite the original test result.

## 10. What should you say during a demonstration?

Use this short explanation:

> “This is a synthetic research prototype for prioritising human fraud review.
> I compare a simple rule, logistic regression and XGBoost using chronological
> data. The threshold is selected before the test period according to review
> capacity. The key question is not only whether the model catches fraud, but
> whether the resulting queue is useful and stable for investigators.”

If you do not understand a result, do not guess. Open `results/latest/metrics.json`
or the dashboard and explain exactly what was measured.

