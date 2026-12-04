Tree-Based Models
=================

Tree-based models for regression and classification.

decision_tree()
---------------

**Purpose**: Single decision tree

**Modes**: regression, classification

**Parameters**:
- tree_depth: Maximum depth (None = unlimited)
- min_n: Minimum samples per leaf

**Example**:

.. code-block:: python

   from py_parsnip import decision_tree

   # Regression
   spec = decision_tree(tree_depth=5, min_n=10).set_mode("regression")
   fit = spec.fit(train, "y ~ .")

   # Classification
   spec = decision_tree(tree_depth=5).set_mode("classification")
   fit = spec.fit(train, "species ~ .")

rand_forest()
-------------

**Purpose**: Random Forest ensemble

**Parameters**:
- trees: Number of trees (default: 100)
- mtry: Features per split (default: sqrt(p))
- min_n: Minimum samples per leaf

**Example**:

.. code-block:: python

   from py_parsnip import rand_forest

   spec = rand_forest(trees=100, mtry=3, min_n=5).set_mode("regression")
   fit = spec.fit(train, "y ~ .")

.. image:: ../_static/images/examples/tree_feature_importance.png
   :alt: Horizontal bar chart of Random Forest feature importances, ranked from lowest to highest
   :width: 100%
   :align: center

extra_trees()
-------------

.. autofunction:: py_parsnip.extra_trees

Extremely Randomized Trees (Extra Trees) from ``sklearn.ensemble``. Similar to
:func:`rand_forest` but uses fully random split thresholds, providing additional
variance reduction. Supports both regression and classification.

**Parameters:**

- ``trees`` (int, default 100): Number of trees.
- ``min_n`` (int, default 2): Minimum samples to split a node.
- ``mtry`` (int, optional): Max features per split. Defaults to ``"sqrt"`` for classification, ``1.0`` for regression.

**Example:**

.. code-block:: python

   from py_parsnip import extra_trees

   # Regression
   fit = extra_trees(trees=200).set_engine("sklearn").fit(data, formula="y ~ .")

   # Classification
   fit = extra_trees().set_engine("sklearn").fit(data, formula="class ~ .", mode="classification")

   # Feature importances in coefficients DataFrame
   outputs, coefs, stats = fit.extract_outputs()

boost_tree()
------------

**Purpose**: Gradient boosting

**Engines**: xgboost, lightgbm, catboost, hist_gradient

**Parameters**:
- trees, tree_depth, learn_rate
- loss_reduction, sample_size, reg_alpha, reg_lambda
- quantile, quantiles (xgboost and lightgbm; do not set both), seed
- hist_gradient ignores reg_alpha, loss_reduction, sample_size, mtry, quantile and quantiles

**Example**:

.. code-block:: python

   from py_parsnip import boost_tree

   # XGBoost
   spec = boost_tree(trees=100, tree_depth=6, learn_rate=0.1).set_mode("regression")
   spec = spec.set_engine("xgboost")

   # LightGBM
   spec = spec.set_engine("lightgbm")

   # CatBoost
   spec = spec.set_engine("catboost")

   fit = spec.fit(train, "y ~ .")

naive_bayes()
-------------

.. autofunction:: py_parsnip.naive_bayes

Gaussian Naive Bayes classifier from ``sklearn.naive_bayes``. Classification-only model
that assumes feature independence. Fast and effective on high-dimensional data.

**Parameters:**

- ``smoothness`` (float, optional): Variance smoothing. ``None`` leaves sklearn's ``var_smoothing`` at 1e-9.

**Predict types:** ``"class"`` (labels), ``"prob"`` (per-class probabilities).

**Example:**

.. code-block:: python

   from py_parsnip import naive_bayes

   fit = naive_bayes().set_engine("sklearn").fit(data, formula="label ~ x1 + x2 + x3")

   preds = fit.predict(test_data, type="prob")   # .pred_<classname> columns
   preds = fit.predict(test_data, type="class")  # .pred_class column

bag_tree()
----------

**Purpose**: Bagged (Bootstrap Aggregated) decision trees. Reduces variance by training
multiple trees on bootstrap samples and averaging their predictions.

**Engines**: sklearn

**Parameters**:

- ``trees``: Number of bootstrap samples/trees (default: 25)
- ``min_n``: Minimum samples per node to split (default: 2)
- ``cost_complexity``: Pruning parameter, maps to ``ccp_alpha`` (default: 0.0)
- ``tree_depth``: Maximum tree depth (default: None, unlimited)

**Example**:

.. code-block:: python

   from py_parsnip import bag_tree

   # Default bagged tree for regression
   spec = bag_tree(trees=50, min_n=5).set_mode("regression")
   fit = spec.fit(train, "y ~ .")
   preds = fit.predict(test)

   # Classification with depth limit
   spec = bag_tree(trees=100, tree_depth=10).set_mode("classification")
   fit = spec.fit(train, "species ~ .")

   # With pruning
   spec = bag_tree(trees=75, cost_complexity=0.01).set_mode("regression")
   fit = spec.fit(train, "y ~ x1 + x2")
   outputs, coefs, stats = fit.extract_outputs()

nearest_neighbor()
------------------

**Purpose**: K-Nearest Neighbors regression. Predicts by averaging the target values
of the k closest training observations.

**Engines**: sklearn

**Parameters**:

- ``neighbors``: Number of neighbors (default: 5)
- ``weight_func``: Weighting function -- ``"uniform"`` or ``"distance"`` (default: ``"uniform"``)
- ``dist_power``: Minkowski distance power, 1=Manhattan, 2=Euclidean (default: 2)

**Example**:

.. code-block:: python

   from py_parsnip import nearest_neighbor

   # Default KNN (5 neighbors, uniform weights, Euclidean distance)
   spec = nearest_neighbor()
   fit = spec.fit(train, "y ~ .")
   preds = fit.predict(test)

   # Distance-weighted with 10 neighbors
   spec = nearest_neighbor(neighbors=10, weight_func="distance")
   fit = spec.fit(train, "y ~ x1 + x2 + x3")

   # Manhattan distance
   spec = nearest_neighbor(neighbors=7, dist_power=1)
   fit = spec.fit(train, "y ~ .")
   outputs, coefs, stats = fit.extract_outputs()

mars()
------

**Purpose**: Multivariate Adaptive Regression Splines. Builds piecewise linear models
using hinge functions to capture non-linear relationships and interactions.

**Engines**: pyearth

**Parameters**:

- ``num_terms``: Maximum number of basis terms
- ``prod_degree``: Maximum interaction degree (1=additive, 2=pairwise interactions)
- ``prune_method``: Pruning method -- ``"none"``, ``"forward"``, or ``"backward"`` (default: ``"backward"``)

**Example**:

.. code-block:: python

   from py_parsnip import mars

   # Basic MARS (additive, backward pruning)
   spec = mars()
   fit = spec.fit(train, "y ~ .")

   # Allow pairwise interactions with limited terms
   spec = mars(num_terms=20, prod_degree=2)
   fit = spec.fit(train, "y ~ x1 + x2 + x3")
   preds = fit.predict(test)
   outputs, coefs, stats = fit.extract_outputs()

.. note::

   The ``pyearth`` package requires C++ build tools on Windows. Use
   ``conda install -c conda-forge pyearth`` for a pre-built wheel.

mlp()
-----

**Purpose**: Multi-Layer Perceptron (neural network) for regression. Flexible
architecture with configurable hidden layers and activation functions.

**Engines**: sklearn

**Parameters**:

- ``hidden_units``: Units per layer -- int or tuple (default: ``(100,)``)
- ``penalty``: L2 regularization strength (default: 0.0001)
- ``epochs``: Maximum training iterations (default: 200)
- ``learn_rate``: Initial learning rate (default: 0.001)
- ``activation``: Hidden layer activation -- ``"relu"``, ``"tanh"``, ``"logistic"``, ``"identity"`` (default: ``"relu"``)

**Example**:

.. code-block:: python

   from py_parsnip import mlp

   # Default MLP (single hidden layer, 100 units)
   spec = mlp()
   fit = spec.fit(train, "y ~ .")

   # Two hidden layers with regularization
   spec = mlp(hidden_units=(100, 50), penalty=0.01, epochs=500)
   fit = spec.fit(train, "y ~ x1 + x2 + x3")
   preds = fit.predict(test)

   # Tanh activation with custom learning rate
   spec = mlp(hidden_units=(64, 32, 16), activation="tanh", learn_rate=0.01)
   fit = spec.fit(train, "y ~ .")
   outputs, coefs, stats = fit.extract_outputs()

rule_fit()
----------

**Purpose**: Interpretable rule-based model that combines linear features with
decision rules extracted from trees, regularized with L1 for sparsity.

**Engines**: imodels

**Parameters**:

- ``max_rules``: Maximum number of rules to generate (default: 10)
- ``tree_depth``: Maximum depth for rule-generating trees (default: 3)
- ``penalty``: L1 regularization strength (default: 0.0)
- ``tree_generator``: Algorithm for tree generation (default: None)

**Example**:

.. code-block:: python

   from py_parsnip import rule_fit

   # Default RuleFit
   spec = rule_fit().set_mode("regression")
   fit = spec.fit(train, "y ~ .")

   # More rules with deeper trees
   spec = rule_fit(max_rules=20, tree_depth=5).set_mode("regression")
   fit = spec.fit(train, "y ~ x1 + x2 + x3")
   preds = fit.predict(test)

   # With L1 regularization for sparser rules
   spec = rule_fit(max_rules=15, penalty=0.01).set_mode("regression")
   fit = spec.fit(train, "y ~ .")
   outputs, coefs, stats = fit.extract_outputs()

When to Use
-----------

**decision_tree()**:
- Interpretability critical
- Simple baseline
- Small datasets

**rand_forest()**:
- General-purpose strong baseline
- Handles non-linearity well
- Robust to outliers

**extra_trees()**:
- Alternative to rand_forest with extra randomization
- Can reduce overfitting on noisy data
- Fast training due to random thresholds

**boost_tree()**:
- Maximum performance needed
- Have tuning budget
- Large datasets

**naive_bayes()**:
- High-dimensional feature spaces
- Fast training and inference
- Text or sparse data classification

**bag_tree()**:
- Reduce variance of single decision tree
- More stable than single tree, simpler than random forest
- Good when all features are relevant (no random feature subsetting)

**nearest_neighbor()**:
- Non-parametric, no training phase
- Small to medium datasets
- Local pattern detection

**mars()**:
- Automatic non-linearity detection
- Interpretable piecewise linear models
- Alternative to GAMs with automatic knot selection

**mlp()**:
- Complex non-linear relationships
- Enough data to train neural network
- Flexible architecture for experimentation

**rule_fit()**:
- Need interpretable rules for stakeholders
- Combine linear and non-linear effects
- Want sparse, human-readable model

See Also
--------

* :doc:`../api/parsnip` - Complete API reference
* :doc:`ensemble_models` - Ensemble methods
