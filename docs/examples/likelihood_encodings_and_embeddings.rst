Likelihood Encodings, Sparse PCA and UMAP
=========================================

Five recipe steps for many-level categorical columns and for numeric embeddings.
``step_lencode_bayes``, ``step_lencode_glm`` and ``step_lencode_mixed`` replace each level
with a shrunken mean of the outcome, so rare levels move toward the grand mean.
``step_pca_sparse`` gives components with zero loadings, and ``step_umap`` gives a seeded
nonlinear embedding (it needs the optional ``umap`` extra).

Encoding, Workflow Fit and Embeddings
-------------------------------------

.. code-block:: python

   import warnings
   import numpy as np
   import pandas as pd
   from py_recipes import recipe
   from py_parsnip import linear_reg
   from py_workflows import workflow
   from py_yardstick import rmse

   warnings.simplefilter("ignore")
   rng = np.random.default_rng(98)
   sizes = {"north": 120, "south": 80, "east": 40, "west": 12, "island": 3}
   effect = {"north": 2.0, "south": -1.0, "east": 0.5, "west": 4.0, "island": -6.0}
   region = rng.permutation([name for name, n in sizes.items() for _ in range(n)])
   x = rng.normal(size=len(region))
   y = 10 + np.array([effect[r] for r in region]) + 1.5 * x + rng.normal(scale=3, size=len(region))
   df = pd.DataFrame({"region": region, "x": x, "y": y})
   train, test = df.iloc[:195], df.iloc[195:]

   # Encoded value per level, next to the row count and raw mean
   table = train.groupby("region")["y"].agg(n="count", raw_mean="mean")
   for name in ["bayes", "glm", "mixed"]:
       rec = getattr(recipe(), "step_lencode_" + name)(["region"], outcome="y")
       table[name] = pd.Series(rec.prep(train).prepared_steps[0].mappings["region"])
   print(table.sort_values("n", ascending=False).round(4))

   # Inside a workflow the encoding is fitted on the training rows only
   rec = recipe("y ~ region + x").step_lencode_mixed(["region"], outcome="y")
   fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
   print("test rmse", round(float(rmse(test["y"], fit.predict(test)[".pred"])["value"].iloc[0]), 4))

   # Sparse PCA: two blocks of columns, one component per block
   n = 300
   block_rng = np.random.default_rng(7)
   f1, f2 = block_rng.normal(size=n), block_rng.normal(size=n)
   blocks = pd.DataFrame(
       {f"a{i}": f1 + 0.3 * block_rng.normal(size=n) for i in range(1, 4)}
       | {f"b{i}": f2 + 0.3 * block_rng.normal(size=n) for i in range(1, 4)}
   )
   blocks["y"] = 2 * f1 - f2 + block_rng.normal(scale=0.5, size=n)
   step = recipe("y ~ .").step_pca_sparse(num_comp=2).prep(blocks).prepared_steps[0]
   print(pd.DataFrame(step.pca.components_.T, index=step.columns, columns=["SPC1", "SPC2"]).round(3))

   # UMAP (needs the optional umap extra); seeded, so a refit gives the same embedding
   first = recipe("y ~ .").step_umap(random_state=42).prep(blocks).bake(blocks)
   second = recipe("y ~ .").step_umap(random_state=42).prep(blocks).bake(blocks)
   print(first.columns.tolist(), np.allclose(first[["UMAP1", "UMAP2"]], second[["UMAP1", "UMAP2"]]))

Output:

.. code-block:: text

            n  raw_mean    bayes      glm    mixed
   region                                         
   north   89   12.3535  12.2836  12.3266  12.3190
   south   61    8.8685   9.0329   8.8857   8.9505
   east    32   11.3548  11.3122  11.3118  11.3328
   west    11   13.3169  12.6052  13.0352  12.9096
   island   2    1.2172   8.2332   4.1237   6.5702
   test rmse 2.7137
        SPC1   SPC2
   a1  0.553  0.000
   a2  0.596  0.000
   a3  0.582  0.000
   b1  0.000  0.578
   b2  0.000  0.561
   b3  0.000  0.592
   ['y', 'UMAP1', 'UMAP2'] True

See textbook Chapter 98 for the full treatment.
