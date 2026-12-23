import os
from datetime import datetime

import anndata as ad
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq
from anndata import AnnData
from nichecompass.models import NicheCompass
from nichecompass.utils import (
    add_gps_from_gp_dict_to_adata,
    compute_communication_gp_network,
    create_new_color_dict,
    extract_gp_dict_from_mebocost_ms_interactions,
    extract_gp_dict_from_nichenet_lrt_interactions,
    extract_gp_dict_from_omnipath_lr_interactions,
    filter_and_combine_gp_dict_gps_v2,
    generate_enriched_gp_info_plots,
    visualize_communication_gp_network,
)


def test_nichecompass_integrate(
    adata: AnnData,
    slide_key: str,
    batch_key: str,
    outdir: str,
    # n_epochs: int,
    indir: str,
    prepare_input_data: bool,
):
    ### Dataset ###
    dataset = "test"
    species = "mouse"
    batches = adata.obs[batch_key].unique().tolist()
    spatial_key = "spatial"
    n_neighbors = 4
    now = datetime.now()
    current_timestamp = "run"

    ### Model ###
    # AnnData keys
    counts_key = "counts"
    adj_key = "spatial_connectivities"
    cat_covariates_keys = [slide_key]
    gp_names_key = "nichecompass_gp_names"
    active_gp_names_key = "nichecompass_active_gp_names"
    gp_targets_mask_key = "nichecompass_gp_targets"
    gp_targets_categories_mask_key = "nichecompass_gp_targets_categories"
    gp_sources_mask_key = "nichecompass_gp_sources"
    gp_sources_categories_mask_key = "nichecompass_gp_sources_categories"
    latent_key = "nichecompass_latent"

    # Architecture
    cat_covariates_embeds_injection = ["gene_expr_decoder"]
    cat_covariates_embeds_nums = [3]
    cat_covariates_no_edges = [True]
    conv_layer_encoder = (
        "gatv2conv"  # gcnconv change to "gatv2conv" if enough compute and memory
    )
    active_gp_thresh_ratio = 0.01

    # Trainer
    n_epochs = 400
    n_epochs_all_gps = 25
    lr = 0.001
    lambda_edge_recon = 500000.0
    lambda_gene_expr_recon = 300.0
    lambda_l1_masked = 0.0  # prior GP  regularization
    lambda_l1_addon = 30.0  # de novo GP regularization
    edge_batch_size = (
        4096  # increase if more memory available or decrease to save memory
    )
    n_sampled_neighbors = 4
    use_cuda_if_available = True

    # Define paths
    ga_data_folder_path = f"{indir}/gene_annotations"
    gp_data_folder_path = f"{indir}/gene_programs"
    so_data_folder_path = f"{indir}/spatial_omics"
    omnipath_lr_network_file_path = f"{gp_data_folder_path}/omnipath_lr_network.csv"
    collectri_tf_network_file_path = (
        f"{gp_data_folder_path}/collectri_tf_network_{species}.csv"
    )
    nichenet_lr_network_file_path = (
        f"{gp_data_folder_path}/nichenet_lr_network_v2_{species}.csv"
    )
    nichenet_ligand_target_matrix_file_path = (
        f"{gp_data_folder_path}/nichenet_ligand_target_matrix_v2_{species}.csv"
    )
    mebocost_enzyme_sensor_interactions_folder_path = (
        f"{gp_data_folder_path}/metabolite_enzyme_sensor_gps"
    )
    gene_orthologs_mapping_file_path = (
        f"{ga_data_folder_path}/human_mouse_gene_orthologs.csv"
    )
    artifacts_folder_path = outdir
    model_folder_path = (
        f"{artifacts_folder_path}/sample_integration/{current_timestamp}/model"
    )
    figure_folder_path = (
        f"{artifacts_folder_path}/sample_integration/{current_timestamp}/figures"
    )

    os.makedirs(model_folder_path, exist_ok=True)
    os.makedirs(figure_folder_path, exist_ok=True)
    os.makedirs(ga_data_folder_path, exist_ok=True)
    os.makedirs(gp_data_folder_path, exist_ok=True)
    os.makedirs(so_data_folder_path, exist_ok=True)

    # Retrieve OmniPath GPs (source: ligand genes; target: receptor genes)
    omnipath_gp_dict = extract_gp_dict_from_omnipath_lr_interactions(
        species=species,
        load_from_disk=not prepare_input_data,
        save_to_disk=prepare_input_data,
        lr_network_file_path=omnipath_lr_network_file_path,
        gene_orthologs_mapping_file_path=gene_orthologs_mapping_file_path,
        plot_gp_gene_count_distributions=False,
        gp_gene_count_distributions_save_path=f"{figure_folder_path}"
        "/omnipath_gp_gene_count_distributions.svg",
    )
    # Retrieve NicheNet GPs (source: ligand genes; target: receptor genes, target genes)
    nichenet_gp_dict = extract_gp_dict_from_nichenet_lrt_interactions(
        species=species,
        version="v2",
        keep_target_genes_ratio=1.0,
        max_n_target_genes_per_gp=250,
        load_from_disk=not prepare_input_data,
        save_to_disk=prepare_input_data,
        lr_network_file_path=nichenet_lr_network_file_path,
        ligand_target_matrix_file_path=nichenet_ligand_target_matrix_file_path,
        gene_orthologs_mapping_file_path=gene_orthologs_mapping_file_path,
        plot_gp_gene_count_distributions=False,
    )
    # Retrieve MEBOCOST GPs (source: enzyme genes; target: sensor genes)
    mebocost_gp_dict = extract_gp_dict_from_mebocost_ms_interactions(
        dir_path=mebocost_enzyme_sensor_interactions_folder_path,
        species=species,
        plot_gp_gene_count_distributions=False,
    )
    # Filter and combine GPs
    gp_dicts = [omnipath_gp_dict, nichenet_gp_dict, mebocost_gp_dict]
    combined_gp_dict = filter_and_combine_gp_dict_gps_v2(gp_dicts, verbose=False)
    print(
        f"Number of gene programs after filtering and combining: "
        f"{len(combined_gp_dict)}."
    )

    ### Prepare AnnData object ###
    adata_batch_list = []

    for batch in batches:
        print(f"Processing batch {batch}...")
        print("Loading data...")
        # adata_batch = sc.read_h5ad(
        #     f"{so_data_folder_path}/{dataset}_{batch}.h5ad")
        adata_batch = adata[adata.obs[batch_key] == batch]

        print("Computing spatial neighborhood graph...\n")
        # Compute (separate) spatial neighborhood graphs
        sq.gr.spatial_neighbors(
            adata_batch,
            coord_type="generic",
            spatial_key=spatial_key,
            n_neighs=n_neighbors,
        )

        # Make adjacency matrix symmetric
        adata_batch.obsp[adj_key] = adata_batch.obsp[adj_key].maximum(
            adata_batch.obsp[adj_key].T
        )
        adata_batch_list.append(adata_batch)
    adata = ad.concat(adata_batch_list, join="inner")

    # Combine spatial neighborhood graphs as disconnected components
    batch_connectivities = []
    len_before_batch = 0
    for i in range(len(adata_batch_list)):
        if i == 0:  # first batch
            after_batch_connectivities_extension = sp.csr_matrix(
                (
                    adata_batch_list[0].shape[0],
                    (adata.shape[0] - adata_batch_list[0].shape[0]),
                )
            )
            batch_connectivities.append(
                sp.hstack(
                    (
                        adata_batch_list[0].obsp[adj_key],
                        after_batch_connectivities_extension,
                    )
                )
            )
        elif i == (len(adata_batch_list) - 1):  # last batch
            before_batch_connectivities_extension = sp.csr_matrix(
                (
                    adata_batch_list[i].shape[0],
                    (adata.shape[0] - adata_batch_list[i].shape[0]),
                )
            )
            batch_connectivities.append(
                sp.hstack(
                    (
                        before_batch_connectivities_extension,
                        adata_batch_list[i].obsp[adj_key],
                    )
                )
            )
        else:  # middle batches
            before_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[i].shape[0], len_before_batch)
            )
            after_batch_connectivities_extension = sp.csr_matrix(
                (
                    adata_batch_list[i].shape[0],
                    (adata.shape[0] - adata_batch_list[i].shape[0] - len_before_batch),
                )
            )
            batch_connectivities.append(
                sp.hstack(
                    (
                        before_batch_connectivities_extension,
                        adata_batch_list[i].obsp[adj_key],
                        after_batch_connectivities_extension,
                    )
                )
            )
        len_before_batch += adata_batch_list[i].shape[0]
    adata.obsp[adj_key] = sp.vstack(batch_connectivities)

    # Add the GP dictionary as binary masks to the adata
    add_gps_from_gp_dict_to_adata(
        gp_dict=combined_gp_dict,
        adata=adata,
        gp_targets_mask_key=gp_targets_mask_key,
        gp_targets_categories_mask_key=gp_targets_categories_mask_key,
        gp_sources_mask_key=gp_sources_mask_key,
        gp_sources_categories_mask_key=gp_sources_categories_mask_key,
        gp_names_key=gp_names_key,
        min_genes_per_gp=2,
        min_source_genes_per_gp=1,
        min_target_genes_per_gp=1,
        max_genes_per_gp=None,
        max_source_genes_per_gp=None,
        max_target_genes_per_gp=None,
    )

    # Initialize model
    model = NicheCompass(
        adata,
        # counts_key=counts_key,
        adj_key=adj_key,
        cat_covariates_embeds_injection=cat_covariates_embeds_injection,
        cat_covariates_keys=cat_covariates_keys,
        cat_covariates_no_edges=cat_covariates_no_edges,
        cat_covariates_embeds_nums=cat_covariates_embeds_nums,
        gp_names_key=gp_names_key,
        active_gp_names_key=active_gp_names_key,
        gp_targets_mask_key=gp_targets_mask_key,
        gp_targets_categories_mask_key=gp_targets_categories_mask_key,
        gp_sources_mask_key=gp_sources_mask_key,
        gp_sources_categories_mask_key=gp_sources_categories_mask_key,
        latent_key=latent_key,
        conv_layer_encoder=conv_layer_encoder,
        active_gp_thresh_ratio=active_gp_thresh_ratio,
    )
    # Train model
    model.train(
        n_epochs=n_epochs,
        n_epochs_all_gps=n_epochs_all_gps,
        lr=lr,
        lambda_edge_recon=lambda_edge_recon,
        lambda_gene_expr_recon=lambda_gene_expr_recon,
        lambda_l1_masked=lambda_l1_masked,
        edge_batch_size=edge_batch_size,
        n_sampled_neighbors=n_sampled_neighbors,
        use_cuda_if_available=use_cuda_if_available,
        verbose=False,
        use_early_stopping=True,
    )

    # Save trained model
    model.save(
        dir_path=f"{model_folder_path}/reference",
        overwrite=True,
        save_adata=True,
        adata_file_name="adata.h5ad",
    )


def test_nichecompass_mapping(
    adata_query_list: AnnData,
    slide_key: str,
    batch_key: str,
    indir: str,
    model_dir: str,
):
    import time
    import warnings

    warnings.filterwarnings("ignore")

    ### Dataset ###
    dataset = "test"
    species = "mouse"
    # batches = adata.obs[batch_key].unique().tolist()
    spatial_key = "spatial"
    n_neighbors = 4
    now = datetime.now()
    current_timestamp = "run"
    mapping_entity_key = "mapping_entity"

    ### Model ###
    # AnnData keys
    counts_key = "counts"
    adj_key = "spatial_connectivities"
    cat_covariates_keys = [batch_key]
    gp_names_key = "nichecompass_gp_names"
    active_gp_names_key = "nichecompass_active_gp_names"
    gp_targets_mask_key = "nichecompass_gp_targets"
    gp_targets_categories_mask_key = "nichecompass_gp_targets_categories"
    gp_sources_mask_key = "nichecompass_gp_sources"
    gp_sources_categories_mask_key = "nichecompass_gp_sources_categories"
    latent_key = "nichecompass_latent"

    # Architecture
    cat_covariates_embeds_injection = ["gene_expr_decoder"]
    cat_covariates_embeds_nums = [3]
    cat_covariates_no_edges = [True]
    conv_layer_encoder = (
        "gatv2conv"  # change to "gatv2conv" if enough compute and memory
    )
    active_gp_thresh_ratio = 0.01

    # Trainer
    n_epochs = 400
    n_epochs_all_gps = 25
    lr = 0.001
    lambda_edge_recon = 500000.0
    lambda_gene_expr_recon = 300.0
    lambda_l1_masked = 0.0  # prior GP  regularization
    lambda_l1_addon = 30.0  # de novo GP regularization
    edge_batch_size = (
        4096  # increase if more memory available or decrease to save memoryle
    )
    n_sampled_neighbors = 4
    use_cuda_if_available = True

    # Define paths
    ga_data_folder_path = f"{indir}/gene_annotations"
    gp_data_folder_path = f"{indir}/gene_programs"
    so_data_folder_path = f"{indir}/spatial_omics"
    omnipath_lr_network_file_path = f"{gp_data_folder_path}/omnipath_lr_network.csv"
    collectri_tf_network_file_path = (
        f"{gp_data_folder_path}/collectri_tf_network_{species}.csv"
    )
    nichenet_lr_network_file_path = (
        f"{gp_data_folder_path}/nichenet_lr_network_v2_{species}.csv"
    )
    nichenet_ligand_target_matrix_file_path = (
        f"{gp_data_folder_path}/nichenet_ligand_target_matrix_v2_{species}.csv"
    )
    mebocost_enzyme_sensor_interactions_folder_path = (
        f"{gp_data_folder_path}/metabolite_enzyme_sensor_gps"
    )
    gene_orthologs_mapping_file_path = (
        f"{ga_data_folder_path}/human_mouse_gene_orthologs.csv"
    )
    # artifacts_folder_path = outdir
    # model_folder_path = (
    #     f"{artifacts_folder_path}/sample_integration/{current_timestamp}/model"
    # )
    # figure_folder_path = (
    #     f"{artifacts_folder_path}/sample_integration/{current_timestamp}/figures"
    # )

    prepare_input_data = False
    # Retrieve OmniPath GPs (source: ligand genes; target: receptor genes)
    omnipath_gp_dict = extract_gp_dict_from_omnipath_lr_interactions(
        species=species,
        load_from_disk=not prepare_input_data,
        save_to_disk=prepare_input_data,
        lr_network_file_path=omnipath_lr_network_file_path,
        gene_orthologs_mapping_file_path=gene_orthologs_mapping_file_path,
        plot_gp_gene_count_distributions=False,
        # gp_gene_count_distributions_save_path=f"{figure_folder_path}"
        # "/omnipath_gp_gene_count_distributions.svg",
    )
    # Retrieve NicheNet GPs (source: ligand genes; target: receptor genes, target genes)
    nichenet_gp_dict = extract_gp_dict_from_nichenet_lrt_interactions(
        species=species,
        version="v2",
        keep_target_genes_ratio=1.0,
        max_n_target_genes_per_gp=250,
        load_from_disk=not prepare_input_data,
        save_to_disk=prepare_input_data,
        lr_network_file_path=nichenet_lr_network_file_path,
        ligand_target_matrix_file_path=nichenet_ligand_target_matrix_file_path,
        gene_orthologs_mapping_file_path=gene_orthologs_mapping_file_path,
        plot_gp_gene_count_distributions=False,
    )
    # Retrieve MEBOCOST GPs (source: enzyme genes; target: sensor genes)
    mebocost_gp_dict = extract_gp_dict_from_mebocost_ms_interactions(
        dir_path=mebocost_enzyme_sensor_interactions_folder_path,
        species=species,
        plot_gp_gene_count_distributions=False,
    )
    # Filter and combine GPs
    gp_dicts = [omnipath_gp_dict, nichenet_gp_dict, mebocost_gp_dict]
    combined_gp_dict = filter_and_combine_gp_dict_gps_v2(gp_dicts, verbose=False)
    print(
        f"Number of gene programs after filtering and combining: "
        f"{len(combined_gp_dict)}."
    )

    ########################
    ### main query logic ###
    ########################
    mapping_times = []
    for i, adata_query in enumerate(adata_query_list):
        current_ref_dir = "reference_" + str(i)
        next_ref_dir = "reference_" + str(i + 1)
        if i == 0:
            current_ref_dir = "reference"
        print(
            f"Loading reference data from {model_dir}/{current_ref_dir}/adata.h5ad...",
            end="",
        )
        adata_ref = sc.read_h5ad(f"{model_dir}/{current_ref_dir}/adata.h5ad")
        adata_ref._sanitize()
        if not sp.issparse(adata_ref.X):
            adata_ref.X = sp.csr_matrix(adata_ref.X)
        print("Reference data loaded.")

        ### 1. Prepare ###
        tstart = time.time()
        adata_batch_list = []
        adata_ref.obs[mapping_entity_key] = "reference"
        print("Processing query batches...")
        query_batches = adata_query.obs[batch_key].unique().tolist()
        for batch in query_batches:
            print(f"Processing batch {batch}...")
            print("Loading data...")
            adata_batch = adata_query[adata_query.obs[batch_key] == batch]

            print("Computing spatial neighborhood graph...\n")
            # Compute (separate) spatial neighborhood graphs
            sq.gr.spatial_neighbors(
                adata_batch,
                coord_type="generic",
                spatial_key=spatial_key,
                n_neighs=n_neighbors,
            )

            # Make adjacency matrix symmetric
            adata_batch.obsp[adj_key] = adata_batch.obsp[adj_key].maximum(
                adata_batch.obsp[adj_key].T
            )
            adata_batch_list.append(adata_batch)
        adata_query = ad.concat(adata_batch_list, join="inner")

        # Combine spatial neighborhood graphs as disconnected components
        batch_connectivities = []
        len_before_batch = 0
        for i in range(len(adata_batch_list)):
            if i == 0:  # first batch
                after_batch_connectivities_extension = sp.csr_matrix(
                    (
                        adata_batch_list[0].shape[0],
                        (adata_query.shape[0] - adata_batch_list[0].shape[0]),
                    )
                )
                batch_connectivities.append(
                    sp.hstack(
                        (
                            adata_batch_list[0].obsp[adj_key],
                            after_batch_connectivities_extension,
                        )
                    )
                )
            elif i == (len(adata_batch_list) - 1):  # last batch
                before_batch_connectivities_extension = sp.csr_matrix(
                    (
                        adata_batch_list[i].shape[0],
                        (adata_query.shape[0] - adata_batch_list[i].shape[0]),
                    )
                )
                batch_connectivities.append(
                    sp.hstack(
                        (
                            before_batch_connectivities_extension,
                            adata_batch_list[i].obsp[adj_key],
                        )
                    )
                )
            else:  # middle batches
                before_batch_connectivities_extension = sp.csr_matrix(
                    (adata_batch_list[i].shape[0], len_before_batch)
                )
                after_batch_connectivities_extension = sp.csr_matrix(
                    (
                        adata_batch_list[i].shape[0],
                        (
                            adata_query.shape[0]
                            - adata_batch_list[i].shape[0]
                            - len_before_batch
                        ),
                    )
                )
                batch_connectivities.append(
                    sp.hstack(
                        (
                            before_batch_connectivities_extension,
                            adata_batch_list[i].obsp[adj_key],
                            after_batch_connectivities_extension,
                        )
                    )
                )
            len_before_batch += adata_batch_list[i].shape[0]
        adata_query.obsp[adj_key] = sp.vstack(batch_connectivities)

        adata_query.obs[mapping_entity_key] = "query"

        # Add the GP dictionary as binary masks to the adata
        add_gps_from_gp_dict_to_adata(
            gp_dict=combined_gp_dict,
            adata=adata_query,
            gp_targets_mask_key=gp_targets_mask_key,
            gp_targets_categories_mask_key=gp_targets_categories_mask_key,
            gp_sources_mask_key=gp_sources_mask_key,
            gp_sources_categories_mask_key=gp_sources_categories_mask_key,
            gp_names_key=gp_names_key,
            min_genes_per_gp=2,
            min_source_genes_per_gp=1,
            min_target_genes_per_gp=1,
            max_genes_per_gp=None,
            max_source_genes_per_gp=None,
            max_target_genes_per_gp=None,
        )

        ### 2. Map ###

        # Loading reference model with query data
        print("Retrieving reference model...")
        model = NicheCompass.load(
            dir_path=f"{model_dir}/{current_ref_dir}",
            adata=adata_query,
            gp_names_key=gp_names_key,
            unfreeze_all_weights=False,
            unfreeze_cat_covariates_embedder_weights=True,
        )
        # Train model
        model.train(
            n_epochs=n_epochs,
            n_epochs_all_gps=n_epochs_all_gps,
            lr=lr,
            lambda_edge_recon=lambda_edge_recon,
            lambda_gene_expr_recon=lambda_gene_expr_recon,
            lambda_l1_masked=lambda_l1_masked,
            edge_batch_size=edge_batch_size,
            n_sampled_neighbors=n_sampled_neighbors,
            use_cuda_if_available=use_cuda_if_available,
        )
        # Save trained model
        model.save(
            dir_path=f"{model_dir}/{next_ref_dir}",
            overwrite=False,
            save_adata=False,
            # adata_file_name="adata.h5ad",
        )

        ### 3. Merge ###
        # Integrate reference and query data
        adata_batch_list = [adata_ref, adata_query]
        adata_reference_query = ad.concat(adata_batch_list, join="inner")

        # Combine spatial neighborhood graphs as disconnected components
        batch_connectivities = []
        len_before_batch = 0
        for i in range(len(adata_batch_list)):
            if i == 0:  # first batch
                after_batch_connectivities_extension = sp.csr_matrix(
                    (
                        adata_batch_list[0].shape[0],
                        (adata_reference_query.shape[0] - adata_batch_list[0].shape[0]),
                    )
                )
                batch_connectivities.append(
                    sp.hstack(
                        (
                            adata_batch_list[0].obsp[adj_key],
                            after_batch_connectivities_extension,
                        )
                    )
                )
            elif i == (len(adata_batch_list) - 1):  # last batch
                before_batch_connectivities_extension = sp.csr_matrix(
                    (
                        adata_batch_list[i].shape[0],
                        (adata_reference_query.shape[0] - adata_batch_list[i].shape[0]),
                    )
                )
                batch_connectivities.append(
                    sp.hstack(
                        (
                            before_batch_connectivities_extension,
                            adata_batch_list[i].obsp[adj_key],
                        )
                    )
                )
            else:  # middle batches
                before_batch_connectivities_extension = sp.csr_matrix(
                    (adata_batch_list[i].shape[0], len_before_batch)
                )
                after_batch_connectivities_extension = sp.csr_matrix(
                    (
                        adata_batch_list[i].shape[0],
                        (
                            adata_reference_query.shape[0]
                            - adata_batch_list[i].shape[0]
                            - len_before_batch
                        ),
                    )
                )
                batch_connectivities.append(
                    sp.hstack(
                        (
                            before_batch_connectivities_extension,
                            adata_batch_list[i].obsp[adj_key],
                            after_batch_connectivities_extension,
                        )
                    )
                )
            len_before_batch += adata_batch_list[i].shape[0]
        adata_reference_query.obsp[adj_key] = sp.vstack(batch_connectivities)

        # Add the GP dictionary as binary masks to the adata
        add_gps_from_gp_dict_to_adata(
            gp_dict=combined_gp_dict,
            adata=adata_reference_query,
            gp_targets_mask_key=gp_targets_mask_key,
            gp_targets_categories_mask_key=gp_targets_categories_mask_key,
            gp_sources_mask_key=gp_sources_mask_key,
            gp_sources_categories_mask_key=gp_sources_categories_mask_key,
            gp_names_key=gp_names_key,
            min_genes_per_gp=2,
            min_source_genes_per_gp=1,
            min_target_genes_per_gp=1,
            max_genes_per_gp=None,
            max_source_genes_per_gp=None,
            max_target_genes_per_gp=None,
        )

        # Load query model with the integrated data
        print("Retrieving query model...")
        model = NicheCompass.load(
            dir_path=f"{model_dir}/{next_ref_dir}",
            adata=adata_reference_query,
            gp_names_key=gp_names_key,
        )

        print("Computing reference query latent GP space...")
        model.adata.obsm[latent_key], _ = model.get_latent_representation(
            adata=model.adata,
            counts_key=counts_key,
            adj_key=adj_key,
            cat_covariates_keys=cat_covariates_keys,
            only_active_gps=True,
            return_mu_std=True,
            node_batch_size=model.node_batch_size_,
        )

        mapping_times.append(time.time() - tstart)

        print("Computing active GPs...")
        model.adata.uns[model.active_gp_names_key_] = model.get_active_gps()

        # Save model
        model.save(
            dir_path=f"{model_dir}/{next_ref_dir}",
            overwrite=True,
            save_adata=True,
            adata_file_name="adata.h5ad",
        )

        print("\n" + "*" * 20)
        print("* finished mapping query batch", i + 1, "*")
        print("* mapping time:", mapping_times[-1], "seconds *")
        print("*" * 20 + "\n")

    return mapping_times
