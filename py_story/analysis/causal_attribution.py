"""
Causal attribution analysis module.

Extracts and interprets causal relationships from recipe preprocessing steps
(PCMCI, VARLiNGAM) to distinguish genuine causal drivers from mere predictive
correlations.

This module helps stakeholders understand:
- Which variables are causal levers (can be manipulated to change outcomes)
- Which variables are predictive markers (correlate but may not cause)
- The strength of causal evidence for each relationship
"""

from typing import Optional, Union, Dict, Literal, TYPE_CHECKING
import pandas as pd
import numpy as np
from dataclasses import dataclass

if TYPE_CHECKING:
    from py_parsnip import ModelFit
    from py_workflows import WorkflowFit


@dataclass
class CausalEvidence:
    """
    Container for causal evidence about a feature.

    Attributes
    ----------
    feature : str
        Feature name
    evidence_level : str
        'strong', 'moderate' or 'none'
    evidence_source : str
        'pcmci', 'varlingam', 'temporal', 'domain', or 'none'
    causal_strength : float
        Numeric strength (higher = stronger causal evidence)
    description : str
        Human-readable description of the evidence
    """

    feature: str
    evidence_level: Literal["strong", "moderate", "weak", "none"]
    evidence_source: Literal["pcmci", "varlingam", "temporal", "domain", "none"]
    causal_strength: float
    description: str


class CausalAnalyzer:
    """
    Analyzes causal relationships from fitted models with causal recipe steps.
    """

    def __init__(
        self,
        fit: Union["ModelFit", "WorkflowFit"],
        target_col: str,
        domain_knowledge: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize causal analyzer.

        Parameters
        ----------
        fit : ModelFit or WorkflowFit
            Fitted model (may contain causal recipe steps)
        target_col : str
            Target variable name
        domain_knowledge : dict, optional
            User-provided causal knowledge mapping feature → causal description
            Example: {'temperature': 'Known physical relationship with sales'}
        """
        self.fit = fit
        self.target_col = target_col
        self.domain_knowledge = domain_knowledge or {}
        self._causal_graph = None
        self._causal_steps = []
        self._lag_columns = None

    def extract_causal_graph(self) -> Optional[pd.DataFrame]:
        """
        Extract causal graph from recipe steps (if present).

        Returns
        -------
        pd.DataFrame or None
            Causal graph with columns:
            - source: Cause variable
            - target: Effect variable
            - strength: Causal strength
            - lag: Time lag (0 for contemporaneous)
            - p_value: Statistical significance (if available)
            - method: 'pcmci' or 'varlingam'

        Returns None if no causal steps found.
        """
        if self._causal_graph is not None:
            return self._causal_graph

        # Extract causal steps from recipe (if WorkflowFit)
        causal_steps = self._find_causal_steps()

        if not causal_steps:
            return None

        # Process each causal step
        edges = []
        for step in causal_steps:
            if "pcmci" in str(type(step)).lower():
                edges.extend(self._extract_pcmci_graph(step))
            elif "varlingam" in str(type(step)).lower():
                edges.extend(self._extract_varlingam_graph(step))

        if not edges:
            return None

        self._causal_graph = pd.DataFrame(edges)
        return self._causal_graph

    def classify_relationships(self, features: list) -> pd.DataFrame:
        """
        Classify each feature as causal or predictive.

        Parameters
        ----------
        features : list
            List of features to classify

        Returns
        -------
        pd.DataFrame
            Classification with columns:
            - feature: Variable name
            - predictive_power: Importance score (from SHAP/importance analysis)
            - causal_evidence: 'strong', 'moderate', 'none' ('weak' is reserved, never returned)
            - causal_source: Source of causal evidence
            - causal_strength: Numeric strength score
            - recommendation: How to communicate this variable to stakeholders

        Examples
        --------
        >>> analyzer = CausalAnalyzer(fit, 'sales')
        >>> classification = analyzer.classify_relationships(['temperature', 'promotion'])
        >>> print(classification)
        """
        # Extract causal graph
        causal_graph = self.extract_causal_graph()

        # Classify each feature
        results = []
        for feature in features:
            evidence = self._classify_feature(feature, causal_graph)
            results.append(
                {
                    "feature": feature,
                    "causal_evidence": evidence.evidence_level,
                    "causal_source": evidence.evidence_source,
                    "causal_strength": evidence.causal_strength,
                    "description": evidence.description,
                    "recommendation": self._get_communication_recommendation(evidence),
                }
            )

        # pd.DataFrame([]) drops to 0 columns when `features` is empty; pin the
        # documented schema explicitly so downstream `['causal_evidence']` access
        # (e.g. ModelStory.get_analysis_summary) never hits a KeyError.
        columns = [
            "feature",
            "causal_evidence",
            "causal_source",
            "causal_strength",
            "description",
            "recommendation",
        ]
        return pd.DataFrame(results, columns=columns)

    def _find_causal_steps(self) -> list:
        """Find causal selection steps in recipe."""
        steps = []

        # For WorkflowFit, extract recipe
        if hasattr(self.fit, "extract_preprocessor"):
            try:
                prep = self.fit.extract_preprocessor()
                if hasattr(prep, "steps"):
                    for step in prep.steps:
                        step_type = str(type(step))
                        if "pcmci" in step_type.lower() or "varlingam" in step_type.lower():
                            steps.append(step)
            except Exception:
                pass

        self._causal_steps = steps
        return steps

    def _extract_pcmci_graph(self, step) -> list:
        """Extract edges from PCMCI step."""
        edges = []

        # PCMCI stores causal_graph as 3D array (n_vars x n_vars x tau_max+1)
        if not hasattr(step, "causal_graph") or step.causal_graph is None:
            return edges

        causal_graph = step.causal_graph
        selected = step.selected_features
        outcome = step.outcome

        # p-values if available
        p_values = step.p_values if hasattr(step, "p_values") else None

        # Extract edges where causal relationship exists
        # causal_graph[i, j, tau] indicates i causes j at lag tau
        # We want edges pointing TO the outcome
        if outcome not in selected:
            return edges

        # Find outcome index
        all_vars = [outcome] + selected
        outcome_idx = 0  # Assuming outcome is first

        # For each potential cause
        for cause_idx, cause_name in enumerate(all_vars):
            if cause_name == outcome:
                continue

            # Check all lags
            for lag in range(causal_graph.shape[2]):
                # causal_graph[cause, target, lag]
                if causal_graph[cause_idx, outcome_idx, lag] != 0:
                    strength = abs(causal_graph[cause_idx, outcome_idx, lag])
                    p_val = p_values.get((cause_name, lag), np.nan) if p_values else np.nan

                    edges.append(
                        {
                            "source": cause_name,
                            "target": outcome,
                            "strength": strength,
                            "lag": lag,
                            "p_value": p_val,
                            "method": "pcmci",
                        }
                    )

        return edges

    def _extract_varlingam_graph(self, step) -> list:
        """Extract edges from VARLiNGAM step."""
        edges = []

        # VARLiNGAM stores causal_matrix (n_vars x n_vars*(lags+1))
        if not hasattr(step, "causal_matrix") or step.causal_matrix is None:
            return edges

        causal_matrix = step.causal_matrix
        selected = step.selected_features
        outcome = step.outcome
        causal_order = step.causal_order if hasattr(step, "causal_order") else []

        # Find outcome index in causal order
        if outcome not in causal_order:
            return edges

        outcome_idx = causal_order.index(outcome)
        n_vars = len(causal_order)

        # Extract contemporaneous effects (first n_vars columns)
        for cause_idx, cause_name in enumerate(causal_order):
            if cause_name == outcome or cause_name not in selected:
                continue

            # Contemporaneous effect
            strength = abs(causal_matrix[outcome_idx, cause_idx])
            if strength > 0.01:  # Threshold for noise
                edges.append(
                    {
                        "source": cause_name,
                        "target": outcome,
                        "strength": strength,
                        "lag": 0,
                        "p_value": np.nan,
                        "method": "varlingam",
                    }
                )

        return edges

    def _classify_feature(
        self, feature: str, causal_graph: Optional[pd.DataFrame]
    ) -> CausalEvidence:
        """Classify a single feature's causal evidence."""
        # Check domain knowledge first
        if feature in self.domain_knowledge:
            return CausalEvidence(
                feature=feature,
                evidence_level="moderate",
                evidence_source="domain",
                causal_strength=0.7,
                description=self.domain_knowledge[feature],
            )

        # Check causal graph
        if causal_graph is not None:
            # Find edges from this feature to target
            edges = causal_graph[causal_graph["source"] == feature]
            if len(edges) > 0:
                # Strong causal evidence from graph
                max_strength = edges["strength"].max()
                method = edges.iloc[0]["method"]
                p_val = edges.iloc[0]["p_value"]

                evidence_desc = f"Causal relationship detected via {method}"
                if not pd.isna(p_val):
                    evidence_desc += f" (p={p_val:.4f})"

                return CausalEvidence(
                    feature=feature,
                    evidence_level="strong",
                    evidence_source=method,
                    causal_strength=float(max_strength),
                    description=evidence_desc,
                )

        # Temporal precedence belongs to how a column was built, not to what it is
        # called: only a column that a recipe ``step_lag`` of this fit produced counts.
        if feature in self._recipe_lag_columns():
            return CausalEvidence(
                feature=feature,
                evidence_level="moderate",
                evidence_source="temporal",
                causal_strength=0.6,
                description="Built by a recipe lag step: temporal precedence suggests "
                "potential causality",
            )

        # No causal evidence - predictive only
        return CausalEvidence(
            feature=feature,
            evidence_level="none",
            evidence_source="none",
            causal_strength=0.0,
            description="Correlation only, causality not established",
        )

    def _recipe_lag_columns(self) -> set:
        """Names of the columns this fit's recipe ``step_lag`` steps produce.

        Empty for a formula fit, or any fit without a prepared recipe. A name that
        merely looks like a lag (``brent_lag_1`` typed into a formula, ``flag_opec``)
        is not in this set.
        """
        if self._lag_columns is not None:
            return self._lag_columns
        columns = set()
        prep = None
        if hasattr(self.fit, "extract_preprocessor"):
            try:
                prep = self.fit.extract_preprocessor()
            except Exception:
                prep = None
        for step in getattr(prep, "steps", None) or []:
            if type(step).__name__ != "PreparedStepLag":
                continue
            for col in getattr(step, "columns", None) or []:
                for lag in getattr(step, "lags", None) or []:
                    columns.add(f"{col}_lag_{lag}")
        self._lag_columns = columns
        return columns

    def _get_communication_recommendation(self, evidence: CausalEvidence) -> str:
        """Get stakeholder communication recommendation."""
        if evidence.evidence_level == "strong":
            return (
                f"Communicate as CAUSAL driver. "
                f"Use action verbs: 'drives', 'influences', 'controls'. "
                f"Stakeholders can treat this as actionable lever."
            )
        elif evidence.evidence_level == "moderate":
            return (
                f"Communicate as LIKELY CAUSAL with caveats. "
                f"Use tentative language: 'likely affects', 'appears to influence'. "
                f"Recommend testing before acting."
            )
        else:
            return (
                f"Communicate as PREDICTIVE ONLY. "
                f"Use correlation language: 'predicts', 'correlates with', 'is associated with'. "
                f"Warn that changing it may not change outcomes."
            )


def extract_causal_graph(
    fit: Union["ModelFit", "WorkflowFit"], target_col: str
) -> Optional[pd.DataFrame]:
    """
    Extract causal graph from fitted model's recipe steps.

    Parameters
    ----------
    fit : ModelFit or WorkflowFit
        Fitted model
    target_col : str
        Target variable name

    Returns
    -------
    pd.DataFrame or None
        Causal graph edges, or None if no causal steps found

    Examples
    --------
    >>> from py_story.analysis import extract_causal_graph
    >>> graph = extract_causal_graph(fit, 'sales')
    >>> if graph is not None:
    ...     print(graph)
    """
    analyzer = CausalAnalyzer(fit, target_col)
    return analyzer.extract_causal_graph()


def classify_relationship(
    feature: str,
    fit: Union["ModelFit", "WorkflowFit"],
    target_col: str,
    domain_knowledge: Optional[Dict[str, str]] = None,
) -> str:
    """
    Classify a single feature's relationship as causal or predictive.

    Parameters
    ----------
    feature : str
        Feature name
    fit : ModelFit or WorkflowFit
        Fitted model
    target_col : str
        Target variable
    domain_knowledge : dict, optional
        User-provided causal knowledge

    Returns
    -------
    str
        Evidence level: 'strong', 'moderate' or 'none'

    Examples
    --------
    >>> from py_story.analysis import classify_relationship
    >>> level = classify_relationship('temperature', fit, 'sales')
    >>> print(level)  # e.g., 'strong' if found in causal graph
    """
    analyzer = CausalAnalyzer(fit, target_col, domain_knowledge)
    graph = analyzer.extract_causal_graph()
    evidence = analyzer._classify_feature(feature, graph)
    return evidence.evidence_level
