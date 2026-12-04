py-story: Model Storytelling
============================

Stakeholder-friendly model explanations and reporting.

Overview
--------

The py-story package provides model storytelling capabilities:

* **ModelStory**: Generate explanations for a single model
* **StorySet**: Compare explanations across multiple models
* Feature importance analysis (unified across SHAP, permutation, coefficients)
* Relationship visualization (PDPs, ICE, ALE plots)
* Causal vs predictive distinction
* LLM-enhanced narrative generation
* Interactive dashboards and HTML/PDF/PPTX reports
* ``variable_report`` / ``variable_reports``: one-page EDA pack per column

Story Classes
-------------

.. automodule:: py_story.story
   :members:
   :undoc-members:
   :show-inheritance:

Analysis
--------

.. automodule:: py_story.narrative.feature_narrator
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_story.analysis.relationships
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_story.analysis.causal_attribution
   :members:
   :undoc-members:
   :show-inheritance:

Visualizations
--------------

.. automodule:: py_story.visualizations
   :members:
   :undoc-members:
   :show-inheritance:

Export
------

.. automodule:: py_story.export.html_report
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_story.export.pdf_report
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_story.export.pptx_report
   :members:
   :undoc-members:
   :show-inheritance:

LLM Integration
---------------

.. automodule:: py_story.llm.narrative_enhancer
   :members:
   :undoc-members:
   :show-inheritance:

Dashboard
---------

.. automodule:: py_story.dash.interactive_dashboard
   :members:
   :undoc-members:
   :show-inheritance:

Narrative Engine
----------------

FeatureNarrator
~~~~~~~~~~~~~~~

.. autoclass:: py_story.narrative.FeatureNarrator
   :members: narrate_feature, narrate_feature_brief
   :undoc-members:
   :show-inheritance:

The ``FeatureNarrator`` generates rich, quantitative narratives for individual
features. It consumes pre-computed analysis DataFrames (importance, relationships,
causal attribution) and produces 3-9 sentence paragraphs covering:

1. Importance rank and relative magnitude
2. Direction and per-unit magnitude (PDP slope)
3. Effect range across the observed feature range
4. Relationship shape (linear, nonlinear sub-types, threshold)
5. ICE heterogeneity
6. Distribution context (feature range and mean)
7. Coefficient interpretation (linear models only)
8. Causal evidence (PCMCI / VARLiNGAM)
9. Actionability recommendation

.. code-block:: python

   from py_story.narrative import FeatureNarrator

   narrator = FeatureNarrator(
       target_col='sales',
       target_stats={'mean': 5000.0, 'std': 1200.0},
       feature_units={'temperature': 'degree F', 'price': '$'},
       model_type='boost_tree'
   )

   # Full narrative (3-9 sentences)
   narrative = narrator.narrate_feature(
       feature='temperature',
       importance_row=importance_df.iloc[0],
       relationship_row=relationship_summary.iloc[0],
       causal_row=causal_df.iloc[0],
       coefficient_row=None,  # Only for linear models
       importance_df=importance_df,
       shape_info={'shape_type': 'diminishing_returns', 'diminishing_point': 85.0},
       ice_info={'description': 'moderately heterogeneous'},
   )
   print(narrative)

   # Brief narrative (1-2 sentences, for executive summary bullets)
   brief = narrator.narrate_feature_brief(
       feature='temperature',
       importance_row=importance_df.iloc[0],
       causal_row=causal_df.iloc[0],
       importance_df=importance_df,
       relationship_row=relationship_summary.iloc[0],
   )
   print(brief)

ModelNarrator
~~~~~~~~~~~~~

.. autoclass:: py_story.narrative.ModelNarrator
   :members: narrate_performance, narrate_model_mechanism, narrate_residual_patterns, narrate_strengths_limitations, narrate_data_scope, narrate_feature_coverage
   :undoc-members:
   :show-inheritance:

The ``ModelNarrator`` generates interpretive paragraphs about overall model
performance, feature coverage, strengths and limitations, and data scope.
It supports 13 model-specific mechanism explanations.

.. code-block:: python

   from py_story.narrative import ModelNarrator

   narrator = ModelNarrator(target_col='sales')

   # Performance interpretation paragraph
   perf = narrator.narrate_performance(
       stats_df,
       target_stats={'mean': 5000.0, 'std': 1200.0}
   )
   print(perf)
   # "The model achieves a good predictive fit for sales, explaining 85.2%
   #  of the total variance. The root mean squared error (RMSE) is 421.30,
   #  representing a typical prediction error of approximately 8.4% of the
   #  average sales..."

   # Model mechanism explanation (dispatches by model type)
   mechanism = narrator.narrate_model_mechanism(
       model_type='boost_tree',
       model_args={'learn_rate': 0.1},
       relationship_summary=rel_summary_df
   )
   print(mechanism)

   # Residual pattern analysis
   residuals = narrator.narrate_residual_patterns(outputs_df)
   print(residuals)

   # Data scope summary
   scope = narrator.narrate_data_scope(
       n_observations=1200,
       n_features=8,
       target_stats={'mean': 5000.0, 'std': 1200.0, 'min': 100.0, 'max': 15000.0},
       date_range=('2020-01-01', '2023-12-31')
   )
   print(scope)

Usage Examples
--------------

Basic ModelStory
~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_story import ModelStory, StorySet

   # Create model story with feature_units for domain-specific labels
   story = ModelStory(
       fit, data, target_col='sales',
       feature_units={'temperature': 'degree F', 'price': '$', 'promotion': 'flag'}
   )

   # Generate feature importance analysis
   importance = story.analyze_importance(method='shap')

   # Analyze relationships (PDPs)
   relationships = story.analyze_relationships()

   # Visualize relationships
   fig = story.plot_relationship(feature='price', plot_type='pdp')
   fig.show()

   # Generate executive summary
   summary = story.generate_executive_summary()
   print(summary)

   # Generate HTML report
   story.export_html('model_report.html')

StorySet Comparison
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_story import StorySet

   # From WorkflowSet results
   story_set = StorySet(wf_set_results, data, 'sales')
   stories = story_set.generate_all_stories(top_n=3)
   comparison = story_set.compare_importance()
   story_set.export_comparison('comparison_report.html')

StorySet.from_stories()
~~~~~~~~~~~~~~~~~~~~~~~

Build a ``StorySet`` from independently created ``ModelStory`` objects:

.. code-block:: python

   from py_story import ModelStory, StorySet

   # Create individual stories
   story_lr = ModelStory(fit_lr, df, 'sales')
   story_lr.analyze_importance()

   story_bt = ModelStory(fit_bt, df, 'sales')
   story_bt.analyze_importance()

   # Combine into a StorySet
   ss = StorySet.from_stories(
       stories={'linear': story_lr, 'boost': story_bt},
       target_col='sales'
   )

   # Compare importance across models
   comparison = ss.compare_importance()
   stable = ss.identify_stable_features()
   consensus = ss.generate_consensus_story()

Important Notes
---------------

**analyze_relationships() returns a dict:**
``ModelStory.analyze_relationships()`` returns a ``dict`` keyed by feature name, where each value is a DataFrame of partial dependence values for that feature (not a single DataFrame).

.. code-block:: python

   rel_dict = story.analyze_relationships()
   # Returns: {'price': pd.DataFrame, 'advertising': pd.DataFrame, ...}
   for feature, rel_df in rel_dict.items():
       slope = rel_df['slope'].mean()
       effect_range = rel_df['effect'].max() - rel_df['effect'].min()
       print(f'{feature}: slope={slope:+.3f}, effect_range={effect_range:.2f}')

**feature_units parameter:**
Pass ``feature_units`` to add domain-specific unit labels to all generated narratives.  This improves readability for stakeholders.

.. code-block:: python

   story = ModelStory(
       fit=fit, data=train, target_col='sales',
       feature_units={'price': '$', 'temperature': '°F', 'distance': 'km'}
   )
   # Narratives now read: "price ($)" and "temperature (°F)"

See Also
--------

* :doc:`../user_guide/storytelling` - User guide for model storytelling
* `Chapter 27 Notebook <../../_md/27-story-model-storytelling.ipynb>`_ - Textbook chapter with worked example

Read next
---------

..
   api-read-next:start

``generate_executive_summary`` defaults to the test split.

* :doc:`Storytelling <../user_guide/storytelling>`
* Textbook chapter ``72-story-importance-relationships`` (Story importance and relationships)
* Textbook chapter ``75-story-reports-narrative-safety`` (Story reports and narrative safety)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   ModelStory(fit: Union[ForwardRef('ModelFit'), ForwardRef('WorkflowFit')], data: pandas.core.frame.DataFrame, target_col: str, causal_graph: Optional[pandas.core.frame.DataFrame] = None, domain_knowledge: Optional[Dict[str, str]] = None, feature_units: Optional[Dict[str, str]] = None)
       Generate stakeholder-friendly explanations for a single model. Combines feature importance, relationship analysis, and causal attribution to create comprehensive narratives and visualizations for non-technical audienc...
   StorySet(workflow_set_results, data: pandas.core.frame.DataFrame, target_col: str)
       Compare explanations across multiple models from WorkflowSet. Parameters ---------- workflow_set_results : WorkflowSetResults or WorkflowSetNestedResults Results from WorkflowSet evaluation data : pd.DataFrame Trainin...
   FeatureNarrator(target_col: str, target_stats: Optional[Dict] = None, feature_units: Optional[Dict] = None, model_type: Optional[str] = None) -> None
       Generates rich, quantitative narratives for individual features. All inputs to :meth:'narrate_feature' are optional except ''feature'' and ''importance_row''. When data is missing the narrator degrades gracefully, omi...
   ModelNarrator(target_col: str) -> None
       Generates rich, interpretive narratives about overall model performance. Parameters ---------- target_col : str Name of the target variable used in all generated narratives. Examples -------- >>> narrator = ModelNarra...
   variable_report(data: 'pd.DataFrame', var: 'str', target: 'Optional[str]' = None, date_col: 'Optional[str]' = None, group_col: 'Optional[str]' = None, selection_results: 'Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]' = None, output: 'str' = 'html') -> 'Union[str, bytes]'
       Return a one-page HTML report, or PDF bytes when ''output="pdf"''. PDF export uses WeasyPrint, the same dependency as ''generate_pdf_report''. When WeasyPrint (or its Pango libraries) is missing, ''output="pdf"'' fall...
   variable_reports(data: 'pd.DataFrame', vars: 'Sequence[str]', target: 'Optional[str]' = None, date_col: 'Optional[str]' = None, group_col: 'Optional[str]' = None, selection_results: 'Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]' = None, output: 'str' = 'html') -> 'Dict[str, Union[str, bytes]]'
       One report per name in ''vars'', keyed by that name.

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autofunction:: py_story.variable_report

.. autofunction:: py_story.variable_reports

..
   api-autodoc-missing:end
