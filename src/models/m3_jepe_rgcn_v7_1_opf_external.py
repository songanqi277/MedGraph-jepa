"""V7.1: V6.1 multimodal/external-knowledge model with OPF readout."""
from src.models.m3_jepe_rgcn_v6_1_external import OncoJEPA as V61OncoJEPA
from src.models.orthogonal_predictive_v7 import OPFReadoutMixin


class OncoJEPA(OPFReadoutMixin, V61OncoJEPA):
    def __init__(self, *args, evidence_gene_matrix, opf_config=None, **kwargs):
        super().__init__(*args, evidence_gene_matrix=evidence_gene_matrix, **kwargs)
        self.setup_opf(opf_config)


def init_m3jepa(*args, evidence_gene_matrix, opf_config=None, **kwargs):
    return OncoJEPA(*args, evidence_gene_matrix=evidence_gene_matrix,
                    opf_config=opf_config, **kwargs)
