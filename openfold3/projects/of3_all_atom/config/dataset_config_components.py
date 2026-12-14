# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Default settings for dataset configurations for all atom project

The main sections of the dataset configuration are:
- MSA processing
- Templates
- Crops
- Loss
"""

from typing import Annotated

from pydantic import BaseModel, BeforeValidator
from pydantic import ConfigDict as PydanticConfigDict

from openfold3.core.config.config_utils import _convert_molecule_type
from openfold3.core.data.resources.residues import MoleculeType


class MSASettings(BaseModel):
    """Settings for processing MSA features.

    Attributes:
        max_rows_paired (int):
            Maximum number of rows for paired MSAs in heteromeric assemblies.
        max_rows (int):
            Maximum number of rows for MSA features including the query sequence +
            paired rows + unpaired rows.
        subsample_with_bands (bool):
            Whether to perform MMSeqs2-style subsampling at different sequence identity
            bands relative to the query sequence. Not currently supported.
        min_chains_paired_partial (int):
            Minimum number of chains for which to generate partially paired rows during
            online pairing. For example, if set to 3 and the query complex has 7 unique
            chains, then paired rows will be generated all 7 chains, any 6 of the 7
            chains ... down to any 3 of the 7 chains.
        pairing_mask_keys (list[str]):
            Masks to apply during online pairing to exclude certain sequences.
        max_seq_per_species (int):
            Max number of sequences to keep per species in each chain's paired MSA.
        moltypes (list[MoleculeType]):
            Molecule types to generate MSA features for. Only "protein" and "rna" are
            supported.
        max_seq_counts (dict[str, int]):
            Maximum number of sequences to read from each MSA file, by file name.
            .sto/.a3m files not named here are not parsed, and a count of 0 reads
            no sequences, including from .npz files. A config value replaces the
            whole default, so it must list every MSA file to parse.
        msas_to_pair (list[str]):
            Designated MSA files to use for online pairing. Requires species information
            to be present in the MSA files in the format outlined in the Precomputed MSA
            How-To Guide.
        aln_order (list):
            The order in which to vertically concatenate the MSA files for each chain.
        paired_msa_order (list):
            The order in which to vertically concatenate pre-paired MSA files for each
            chain, if provided.
    """

    max_rows_paired: int = 8191
    max_rows: int = 16384
    subsample_with_bands: bool = False
    min_chains_paired_partial: int = 2
    pairing_mask_keys: list[str] = ["shared_by_two", "less_than_600"]
    max_seq_per_species: int = 600
    moltypes: Annotated[list[MoleculeType], BeforeValidator(_convert_molecule_type)] = [
        MoleculeType.PROTEIN,
        MoleculeType.RNA,
    ]
    max_seq_counts: dict[str, int] = {
        "uniref90_hits": 10000,
        "uniprot_hits": 50000,
        "bfd_uniclust_hits": 10000000,
        "bfd_uniref_hits": 10000000,
        "cfdb_uniref30": 10000000,
        "cfdb_hits": 10000000,
        "mgnify_hits": 5000,
        "rfam_hits": 10000,
        "rnacentral_hits": 10000,
        "nt_hits": 10000,
        "nucleotide_collection_hits": 10000,
        "concat_cfdb_uniref100_filtered": 10000000,
        "mmseqs_colabfold": 10000000,
        "colabfold_main": 16384,
        "colabfold_paired": 8192,
    }
    msas_to_pair: list[str] = ["uniprot_hits", "uniprot"]
    aln_order: list = [
        "uniref90_hits",
        "bfd_uniclust_hits",
        "bfd_uniref_hits",
        "cfdb_uniref30",
        "cfdb_hits",
        "mgnify_hits",
        "rfam_hits",
        "rnacentral_hits",
        "nt_hits",
        "nucleotide_collection_hits",
        "concat_cfdb_uniref100_filtered",
        "mmseqs_colabfold",
        "colabfold_main",
        "dummy",  # aln containing only query; used for MSA-free inference
    ]
    subsample_main: bool = True
    keep_subsampled_order: bool = True
    paired_msa_order: list = ["colabfold_paired"]


class TemplateSettings(BaseModel):
    """Settings for processing Template features."""

    model_config = PydanticConfigDict(extra="forbid")

    n_templates: int = 4
    take_top_k: bool = False
    min_n_tokens_per_chain: int = 5


# The settings classes below with different defaults are subclasses rather than
# instances of the base class with different values, so that a partial section
# in a config (e.g. `template: {n_templates: 2}`) keeps them: pydantic builds a
# partial section from the field type's defaults.


class InferenceMSASettings(MSASettings):
    """MSA settings for inference, also used for validation."""

    subsample_main: bool = False


class InferenceTemplateSettings(TemplateSettings):
    """Template settings for inference, also used for validation."""

    take_top_k: bool = True


class CropWeights(BaseModel):
    contiguous: float = 0.2
    spatial: float = 0.4
    spatial_interface: float = 0.4


class MonomerCropWeights(CropWeights):
    contiguous: float = 0.25
    spatial: float = 0.75
    spatial_interface: float = 0.0


class TokenCropSettings(BaseModel):
    """Settings for "standard" token-wise cropping."""

    enabled: bool = True
    token_budget: int = 384
    crop_weights: CropWeights = CropWeights()


class MonomerTokenCropSettings(TokenCropSettings):
    crop_weights: MonomerCropWeights = MonomerCropWeights()


class DisabledTokenCropSettings(TokenCropSettings):
    enabled: bool = False


class ChainCropSettings(BaseModel):
    """Settings for chain-wise "pre-cropping" that limits the max. number of chains."""

    enabled: bool = False
    n_chains: int = 20
    interface_distance_threshold: float = 15.0
    ligand_inclusion_distance: float = 5.0


class EnabledChainCropSettings(ChainCropSettings):
    enabled: bool = True


class CropSettings(BaseModel):
    """Settings for crop featurization."""

    token_crop: TokenCropSettings = TokenCropSettings()
    chain_crop: ChainCropSettings = ChainCropSettings()


class ChainCroppedCropSettings(CropSettings):
    """Crop settings with chain-wise pre-cropping enabled."""

    chain_crop: EnabledChainCropSettings = EnabledChainCropSettings()


class MonomerCropSettings(CropSettings):
    token_crop: MonomerTokenCropSettings = MonomerTokenCropSettings()


class ValidationCropSettings(CropSettings):
    token_crop: DisabledTokenCropSettings = DisabledTokenCropSettings()


class LossWeights(BaseModel):
    bond: float = 0.0
    smooth_lddt: float = 4.0
    mse: float = 4.0
    distogram: float = 3e-2
    experimentally_resolved: float = 1e-4
    plddt: float = 1e-4
    pae: float = 1e-4
    pde: float = 1e-4


class DistillationLossWeights(LossWeights):
    """Loss weights for distillation sets, which have no confidence losses."""

    experimentally_resolved: float = 0.0
    plddt: float = 0.0
    pae: float = 0.0
    pde: float = 0.0


class LossConfig(BaseModel):
    """Settings for loss weights."""

    min_resolution: float = 0.1
    max_resolution: float = 4.0
    confidence_loss_names: list[str] = [
        "plddt",
        "pde",
        "experimentally_resolved",
        "pae",
    ]
    loss_weights: LossWeights = LossWeights()


class DistillationLossConfig(LossConfig):
    loss_weights: DistillationLossWeights = DistillationLossWeights()


class SampleWeights(BaseModel):
    """Datapoint sampling weights for the weighted PDB datasets (AF3 SI section
    2.5.1, Algorithm 1)."""

    model_config = PydanticConfigDict(extra="forbid")

    a_prot: float = 3.0
    a_nuc: float = 3.0
    a_ligand: float = 1.0
    w_chain: float = 0.5
    w_interface: float = 1.0
