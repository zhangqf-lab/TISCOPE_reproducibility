"""Initialize the BANKSY neighborhood graphs.

Yifei Aug 2023"""

from typing import Tuple

import anndata

from .main import generate_spatial_weights_fixed_nbrs, median_dist_to_nearest_neighbour


def initialize_banksy(adata: anndata.AnnData,
                      coord_keys: Tuple[str],
                      num_neighbours: int = 15,
                      nbr_weight_decay: str = 'scaled_gaussian',
                      max_m: int = 1,
                      ) -> dict:
    '''Main Function that initializes the BANKSY Object as a dictionary

    Input Args:
        adata (AnnData): AnnData object containing the data matrix

        num_neighbours or k_geom (int) : The number of neighbours in which the edges,
        weights and theta graph are constructed

        nbr_weight_decay (str): Type of neighbourhood decay function, can be 'scaled_gaussian' or 'reciprocal'

        max_m (int): Maximum order of azimuthal gabor filter, we recommend a default of 1


    '''

    banksy_dict = {}  # Dictionary containing all the information across different parameter settings during runtime

    weights_graphs = {}  # Sub-dictionary containing weighted graph

    # Find median distance to closest neighbours
    nbrs = median_dist_to_nearest_neighbour(adata, key=coord_keys[2])

    for m in range(max_m + 1):

        weights_graph, _, _ = generate_spatial_weights_fixed_nbrs(
            adata.obsm[coord_keys[2]],
            m=m,
            num_neighbours=num_neighbours,
            decay_type=nbr_weight_decay,
            nbr_object=nbrs,
            verbose=False,
            max_radius=None
        )

        weights_graphs[m] = weights_graph

    banksy_dict[nbr_weight_decay] = {"weights": weights_graphs}

    return banksy_dict
