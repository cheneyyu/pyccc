"""CellChat-like CCC analysis and plotting for Scanpy/AnnData."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("pyccc")
except _PackageNotFoundError:  # Uninstalled source checkout.
    __version__ = "0+unknown"

from .analysis import CCCResult, compute_communication, compute_pathway_communication, identify_overexpressed_genes, identify_overexpressed_interactions
from .cellchat_bridge import export_cellchat, export_cellchat_merged
from .database import CellChatDB, filter_lr_table, load_cellchatdb, load_lr_table, load_omnipath_interactions, toy_lr_table
from .dbfree_candidates import DBFreeCandidateConfig, generate_lr_candidates_dbfree
from .density import build_predicted_lr_table, estimate_lr_density_prior, evaluate_predicted_lr_density_prior
from .scaling import audit_expression_scale, rescale_hill_scores
from .direction import audit_hill_direction, audit_hill_sum
from .receivers import rank_receivers
from .interface_prior import build_reference as build_contact_reference, pool_reference as pool_contact_reference, rank_contact_mass
from .donors import donor_communication, DonorSummary
from .diff import DifferentialCCC, compare_communication, compare_samples, pairwise_pathway_embedding, rank_pathway_similarity, signaling_changes
from .derived_trace import (
    DerivedTraceResult,
    plot_condition_contrast,
    plot_signaling_roles,
    prepare_condition_contrast,
    prepare_signaling_roles,
    traceability_coverage_matrix,
)
from .embeddings import ESMC_300M_MODEL_NAME, embed_proteins_esmc
from .expression import signaling_expression_frame, signaling_expression_values
from .liana_bridge import from_liana_results, run_liana
from .importers import (
    ImportProvenance,
    ScoreSpec,
    import_cellchat_results,
    import_liana_results,
)
from .lr_alignment import LRAlignment, align_lr_sequences
from .lr_prediction import DBFREE_STACK_NAME, DBFREE_V1_STACK_NAME, DEFAULT_DBFREE_PAIR_MODEL, DEFAULT_DBFREE_ROLE_MODEL, compute_dbfree_communication, evaluate_lr_model_quality_gates, predict_lr_dbfree, score_lr_candidates, train_lr_link_predictor
from .model_resources import (
    ANIMAL_DBFREE_PAIR_MODEL,
    ANIMAL_DBFREE_PAIR_MODEL_V0,
    ANIMAL_DBFREE_PAIR_MODEL_V1,
    ANIMAL_DBFREE_ROLE_MODEL,
    ANIMAL_DBFREE_ROLE_MODEL_V0,
    ANIMAL_DBFREE_ROLE_MODEL_V1,
    UNIVERSAL_DBFREE_PAIR_MODEL_V0,
    UNIVERSAL_DBFREE_ROLE_MODEL_V0,
)
from .lr_metric_workflow import compute_metric_communication, score_metric_candidates
from .lr_resources import load_training_lr_resources, training_lr_to_cellchatdb
from .patterns import CommunicationPatterns, communication_pattern_matrix, compute_communication_patterns, compute_pathway_clusters, compute_pathway_embedding, compute_pathway_similarity, select_communication_pattern_number
from .pair_features import LRPairFeatures, make_lr_pair_features
from ._plot_data import PreparedTraceView, TraceSelection, load_trace_sidecar, prepare_lr_bubbles, prepare_network_edges, prepare_pathway_bars, trace_mark, write_trace_sidecar
from .report import save_cellchat_report
from .render_trace import (
    RenderedPrimitive,
    RenderTraceArchive,
    enable_matplotlib_trace,
    load_render_trace_sidecar,
    mark_id_from_matplotlib_artist,
    mark_id_from_matplotlib_pick,
    mark_id_from_plotly_event,
    mark_id_from_svg_element,
    matplotlib_primitives,
    plotly_mark_id,
    plotly_primitives,
    plotnine_built_primitives,
    plotnine_mark_id,
    trace_matplotlib_pick,
    trace_plotly_event,
    trace_svg_element,
)
from .interactive import interactive_bubble, interactive_network_edges, interactive_pathway_bar, interactive_pathway_river, interactive_pattern_river, save_interactive_html
from .roles import predict_protein_roles, train_protein_role_classifier
from .sequence import load_cds_translations, load_protein_fasta, match_expression_genes, protein_table_from_adata_var
from .spatial_validation import SpatialValidationReport, validate_spatial_lr_table
from .training_data import LRTrainingTable, build_lr_training_table

__all__ = [
    "CCCResult",
    "CellChatDB",
    "CommunicationPatterns",
    "DerivedTraceResult",
    "DifferentialCCC",
    "PreparedTraceView",
    "RenderedPrimitive",
    "RenderTraceArchive",
    "TraceSelection",
    "ImportProvenance",
    "ScoreSpec",
    "DBFREE_STACK_NAME",
    "DBFREE_V1_STACK_NAME",
    "DBFreeCandidateConfig",
    "DEFAULT_DBFREE_PAIR_MODEL",
    "DEFAULT_DBFREE_ROLE_MODEL",
    "ANIMAL_DBFREE_PAIR_MODEL",
    "ANIMAL_DBFREE_PAIR_MODEL_V0",
    "ANIMAL_DBFREE_PAIR_MODEL_V1",
    "ANIMAL_DBFREE_ROLE_MODEL",
    "ANIMAL_DBFREE_ROLE_MODEL_V0",
    "ANIMAL_DBFREE_ROLE_MODEL_V1",
    "UNIVERSAL_DBFREE_PAIR_MODEL_V0",
    "UNIVERSAL_DBFREE_ROLE_MODEL_V0",
    "ESMC_300M_MODEL_NAME",
    "LRAlignment",
    "LRPairFeatures",
    "LRTrainingTable",
    "SpatialValidationReport",
    "align_lr_sequences",
    "build_lr_training_table",
    "build_predicted_lr_table",
    "communication_pattern_matrix",
    "compare_communication",
    "compare_samples",
    "audit_expression_scale",
    "audit_hill_direction",
    "audit_hill_sum",
    "rescale_hill_scores",
    "rank_receivers",
    "build_contact_reference",
    "pool_contact_reference",
    "rank_contact_mass",
    "donor_communication",
    "DonorSummary",
    "compute_communication",
    "compute_dbfree_communication",
    "compute_metric_communication",
    "compute_communication_patterns",
    "compute_pathway_clusters",
    "compute_pathway_embedding",
    "compute_pathway_communication",
    "compute_pathway_similarity",
    "export_cellchat",
    "export_cellchat_merged",
    "filter_lr_table",
    "from_liana_results",
    "embed_proteins_esmc",
    "enable_matplotlib_trace",
    "estimate_lr_density_prior",
    "evaluate_predicted_lr_density_prior",
    "evaluate_lr_model_quality_gates",
    "generate_lr_candidates_dbfree",
    "identify_overexpressed_genes",
    "identify_overexpressed_interactions",
    "interactive_bubble",
    "interactive_network_edges",
    "interactive_pathway_bar",
    "interactive_pathway_river",
    "interactive_pattern_river",
    "import_cellchat_results",
    "import_liana_results",
    "load_cellchatdb",
    "load_cds_translations",
    "load_lr_table",
    "load_omnipath_interactions",
    "load_protein_fasta",
    "load_training_lr_resources",
    "load_trace_sidecar",
    "load_render_trace_sidecar",
    "make_lr_pair_features",
    "match_expression_genes",
    "mark_id_from_matplotlib_artist",
    "mark_id_from_matplotlib_pick",
    "mark_id_from_plotly_event",
    "mark_id_from_svg_element",
    "matplotlib_primitives",
    "protein_table_from_adata_var",
    "prepare_lr_bubbles",
    "prepare_network_edges",
    "prepare_pathway_bars",
    "prepare_condition_contrast",
    "prepare_signaling_roles",
    "pairwise_pathway_embedding",
    "predict_lr_dbfree",
    "predict_protein_roles",
    "plot_condition_contrast",
    "plot_signaling_roles",
    "plotly_mark_id",
    "plotly_primitives",
    "plotnine_built_primitives",
    "plotnine_mark_id",
    "rank_pathway_similarity",
    "run_liana",
    "save_cellchat_report",
    "save_interactive_html",
    "score_lr_candidates",
    "score_metric_candidates",
    "select_communication_pattern_number",
    "signaling_expression_frame",
    "signaling_expression_values",
    "signaling_changes",
    "toy_lr_table",
    "train_lr_link_predictor",
    "train_protein_role_classifier",
    "training_lr_to_cellchatdb",
    "trace_mark",
    "trace_matplotlib_pick",
    "trace_plotly_event",
    "trace_svg_element",
    "traceability_coverage_matrix",
    "validate_spatial_lr_table",
    "write_trace_sidecar",
]
