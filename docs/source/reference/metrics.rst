Metrics
=======

Reading training metrics
------------------------

Metrics labelled ``train population`` come from the users sampled for
training; ``val population`` metrics come from the federated validation
users. A ``Central val`` metric instead evaluates a centrally held dataset
through :class:`~pfl.callback.central_evaluation.CentralEvaluationCallback`.
The central dataset is not associated with a user.

For neural network algorithms, metrics labelled ``before local training``
evaluate the starting model on a user's data. Comparing them with metrics
``after local training`` shows how local adaptation changes performance.
The ordinary federated algorithm evaluates validation users without local
training. Personalized algorithms can also train on validation users and
evaluate on their local validation partition, measuring personalization.
Evaluation frequency and the chosen algorithm affect which metrics appear.

The simulated backend reports these population-level quantities:

* ``number of devices``: the number of users processed in the sampled cohort.
* ``number of data points``: the average number of data points per sampled
  user. Its weighted value retains the sum across users.
* ``total weight``: the average of the weights in the users' weighted
  statistics returned by the algorithm. Its weighted value retains the sum
  of those weights. Reweighting postprocessors do not affect this metric,
  because it is recorded before statistics postprocessing.

When a model update is available, ``number of parameters`` counts the
parameters in that update. Some model implementations also report the central
optimizer's ``learning rate``. ``Central val | number of data points`` counts
the centrally held evaluation dataset rather than federated user data.

.. automodule:: pfl.metrics
   :members:
