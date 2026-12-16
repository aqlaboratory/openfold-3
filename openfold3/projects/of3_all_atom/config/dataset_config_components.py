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

from datetime import date
from typing import Annotated

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)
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


class TemplateFilterConfig(BaseModel):
    """Which hit rows of a template alignment are usable templates.

    The field names match the hit filter's runtime settings
    (``TemplateHitFilterSettings``), which are built from this section.

    Attributes:
        max_subsequence_ratio (float | None):
            Reject a hit whose residues are an exact substring of the query and cover
            more than this fraction of it. None disables the check.
        min_hit_length (int | None):
            Reject a hit with fewer residues. None disables the check.
        min_resolved_fraction (float):
            Keep a hit only if at least one of its aligned template residues is
            resolved and the resolved ones are at least this fraction of them. 0 keeps
            every hit with one resolved aligned residue.
        min_align_ratio (float | None):
            Reject a hit whose aligned residues are at most this fraction of the query
            length. None disables the check.
    """

    model_config = PydanticConfigDict(extra="forbid")

    max_subsequence_ratio: float | None = Field(default=0.95, gt=0.0, le=1.0)
    min_hit_length: NonNegativeInt | None = 10
    min_resolved_fraction: float = Field(default=0.10, ge=0.0, le=1.0)
    min_align_ratio: float | None = Field(default=0.1, ge=0.0, le=1.0)


#: Template release date cutoff of the PDB validation set, the last release date
#: of the PDB snapshot the AlphaFold3 training set was built from
PDB_TEMPLATE_CUTOFF = date(2021, 9, 30)


class TemplateCacheSettings(BaseModel):
    """Per-worker cache of the template selection.

    The cache only memoizes results, so the selected templates do not depend on this
    setting. A size of 0 turns the cache off.

    Attributes:
        template_chain_cache_max_bytes (int):
            Byte bound of the per-worker cache of parsed template chains. Off for
            training; 512 MiB by default at inference.
    """

    model_config = PydanticConfigDict(extra="forbid")

    template_chain_cache_max_bytes: NonNegativeInt = 0


class TemplateSettings(BaseModel):
    """Settings for selecting and processing template features.

    Release dates are inclusive: a template released on or before the cutoff is kept,
    where the cutoff is the earlier of ``max_release_date`` and the query release date
    minus ``min_release_date_diff_days``. Either part can be unset.

    Attributes:
        n_templates (int):
            Number of template slots per chain.
        take_top_k (bool):
            Whether to use the first ``n_templates`` selected templates instead of a
            random draw.
        min_n_tokens_per_chain (int):
            Minimum number of tokens of a chain in the crop for it to get templates.
        max_hits (int):
            Number of templates selected per chain, from which the random draw is
            made.
        max_release_date (date | None):
            Latest release date of a template. None sets no fixed date.
        min_release_date_diff_days (int | None):
            Minimum number of days between a template's release date and the query's.
            Needs a query release date, so it only applies to PDB training datasets.
        filter (TemplateFilterConfig):
            Which hit rows are usable templates.
        cache (TemplateCacheSettings):
            Per-worker cache.
    """

    model_config = PydanticConfigDict(extra="forbid")

    n_templates: int = 4
    take_top_k: bool = False
    min_n_tokens_per_chain: int = 5
    max_hits: PositiveInt = 20
    max_release_date: date | None = None
    min_release_date_diff_days: NonNegativeInt | None = None
    filter: TemplateFilterConfig = TemplateFilterConfig()
    cache: TemplateCacheSettings = TemplateCacheSettings()


# The settings classes below with different defaults are subclasses rather than
# instances of the base class with different values, so that a partial section
# in a config (e.g. `template: {n_templates: 2}`) keeps them: pydantic builds a
# partial section from the field type's defaults.


class InferenceMSASettings(MSASettings):
    """MSA settings for inference, also used for validation."""

    subsample_main: bool = False


class InferenceTemplateCacheSettings(TemplateCacheSettings):
    """Template cache of an inference run: 512 MiB per dataloader worker.

    Inference reads the same template chains again for every seed and diffusion
    sample of a query, which training never does.
    """

    template_chain_cache_max_bytes: NonNegativeInt = 512 * 2**20


class InferenceTemplateSettings(TemplateSettings):
    """Template settings for inference."""

    take_top_k: bool = True
    cache: InferenceTemplateCacheSettings = InferenceTemplateCacheSettings()

    @model_validator(mode="after")
    def _reject_release_date_diff(self) -> "InferenceTemplateSettings":
        """``min_release_date_diff_days`` is measured from the query's release date,
        which an inference query does not have."""
        if self.min_release_date_diff_days is not None:
            raise ValueError(
                "template.min_release_date_diff_days needs a query release date, "
                "which inference queries do not have. Use template.max_release_date."
            )
        return self


class WeightedPDBTemplateSettings(TemplateSettings):
    """Template settings of the weighted PDB datasets: a template must have been
    released at least 60 days before the query structure."""

    min_release_date_diff_days: NonNegativeInt | None = 60


class ProteinMonomerTemplateSettings(TemplateSettings):
    """Template settings of the protein monomer distillation set."""

    max_release_date: date | None = date(2018, 4, 30)


class DisorderedPDBTemplateSettings(TemplateSettings):
    """Template settings of the disordered PDB dataset: as for the weighted PDB
    datasets, a template must have been released at least 60 days before the query
    structure."""

    min_release_date_diff_days: NonNegativeInt | None = 60


class ValidationTemplateSettings(TemplateSettings):
    """Template settings of the validation set: the top hits, as at inference, with
    the release date cutoff of the training data.

    Not a subclass of :class:`InferenceTemplateSettings`: validation runs inside
    training, one pass per epoch, so it keeps the training chain cache rather than
    the much larger one an inference run needs for its repeated reads.
    """

    take_top_k: bool = True
    max_release_date: date | None = PDB_TEMPLATE_CUTOFF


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
