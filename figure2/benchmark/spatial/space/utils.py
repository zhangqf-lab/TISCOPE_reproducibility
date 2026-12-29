import time, gc
import numpy as np
import anndata
from scipy.sparse import issparse


def create_nbr_matrix(adata,
                      banksy_dict: dict):
    '''Computes the neighbour averaged feature matrices'''
    # Create neighbour matrices
    start_time = time.perf_counter()

    X_dense = convert2dense(adata.X)

    # m == 0, the Nbr matrix, before AGF
    nbr_matrices = {}
    nbr_mat_0 = banksy_dict['uniform']['weights'][0] @ X_dense
    nbr_matrices[0] = nbr_mat_0
    gc.collect()

    print(f'Ran \'Create Neighbour Matrix\' in {round((time.perf_counter() - start_time) / 60, 2)} mins')
    return nbr_matrices


def convert2dense(X):
    '''Auxiliary function to convert sparse matrix to dense'''
    if isinstance(X, np.ndarray):
        return X
    if issparse(X) or isinstance(X, anndata._core.views.ArrayView):
        X = X.toarray()
    else:
        raise TypeError("sparse format not recognised")

    print('Check if X contains only finite (non-NAN) values')
    assert np.isfinite(X).all()

    return X
