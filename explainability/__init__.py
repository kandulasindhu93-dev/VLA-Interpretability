"""Attribution utilities. These are saliency estimates, not causal claims."""
from .concepts import concept_payload, select_concept
from .spatial import spatial_saliency
from .language import token_importance
from .temporal import temporal_evidence
from .visualization import save_explanation_figures
