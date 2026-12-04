"""
py-story: Model Storytelling and Interpretability for Stakeholders

This package provides tools for generating stakeholder-friendly explanations
of machine learning models, including:

- Feature importance analysis (unified across SHAP, permutation, coefficients)
- Relationship visualization (PDPs, ICE, ALE plots)
- Causal vs predictive distinction
- Narrative generation for non-technical audiences
- Interactive dashboards and reports

Key Classes
-----------
ModelStory : Generate explanations for a single model
StorySet : Compare explanations across multiple models (WorkflowSet)

Example Usage
-------------
>>> from py_story import ModelStory
>>> from py_parsnip import linear_reg
>>>
>>> spec = linear_reg()
>>> fit = spec.fit(data, 'sales ~ temperature + promotion')
>>>
>>> story = ModelStory(fit, data, target_col='sales')
>>> print(story.generate_executive_summary())
>>> story.create_dashboard('dashboard.html')
"""

from py_story.story import ModelStory, StorySet
from py_story.narrative import FeatureNarrator, ModelNarrator
from py_story.variable_report import variable_report, variable_reports

__version__ = "1.1.0"

__all__ = [
    "ModelStory",
    "StorySet",
    "FeatureNarrator",
    "ModelNarrator",
    "variable_report",
    "variable_reports",
]
