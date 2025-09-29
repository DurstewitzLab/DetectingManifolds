module FindManifolds

# External dependencies
using SCYFI
using LinearAlgebra
using Plots
using Arblib 
using Distributions
using LaTeXStrings
using NPZ
using Combinatorics
using Clustering
using Statistics
using Random

# Include the separate source files
include("backwards.jl")
include("manifolds_ALRNN.jl")
include("manifolds_shPLRNN.jl")
include("helpers.jl")

export get_latent_time_series_backwards,
    latent_step_backwards,
    latent_step_big_float,
    generate_bitflip_k,
    euclidean_distance,
    find_pca_dimension,
    analyze_clustered_pca,
    filter_by_points,
    construct_alrnn_relu_matrix,
    initialize_on_manifold,
    initialize_on_manifold_basis,
    construct_relu_matrix,
    try_activation_pattern,
    check_consistency,
    initialize_on_manifold,
    propagate_to_next_region,
    analyze_manifold_dimension,
    plot_1d_manifold,
    visualize_manifold_3d,
    visualize_manifold_components,
    plot_2d_manifold,
    find_manifold_boundaries,
    visualize_manifold_analysis,
    find_manifold_boundaries,
    perform_pca_on_regions1,
    find_pca_dimension_
    identify_regions_and_capture_flow,
    get_region,
    latent_step_backwards_batch,
    latent_step_big_float,
    latent_step_backwards,
    latent_step,
    propagate_points_until_new_region,
    perform_pca_on_regions1,
    sample_from_basis ,
    latent_step_backwards_batch
    
end  # module FindManifolds