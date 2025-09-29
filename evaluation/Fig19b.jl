using Plots
using NPZ
using SCYFI
using GTF
using LinearAlgebra
using MultivariateStats
using Arblib
using Combinatorics
using Random
using ManifoldLearning
using Distances
using FindManifolds
using FindManifolds: perform_pca_on_regions1
using BenchmarkTools
using Statistics


function initialize_on_manifold_basis(
    eigenvectors::Matrix{<:Real},
    base_point::Vector{<:Real},
    idx_stable::Vector{Int},
    λ_stable::Vector{<:Real};  # Now required parameter
    factor=1.0,
    batch_size=1000,
    basis_type=:orthonormal,
    num_relus=nothing,
    n_points_needed=1000,
    emphasis=:neutral,
    power=1.0
)
    # Extract relevant eigenvectors and orthogonalize
    E_stable = real(eigenvectors[:, idx_stable])
    
    # Handle empty basis case
    if isempty(idx_stable)
        return Vector{Vector{Float64}}(), Matrix{Float64}(undef, 0, 0)
    end

    # Orthogonalization with eigenvalue preservation
    if basis_type == :orthonormal
        # Get QR decomposition
        F = qr(E_stable)
        basis = Matrix(F.Q)
        R = F.R
        
        # Transform eigenvalues to new basis
        transformed_operator = R * Diagonal(λ_stable) * inv(R)
        # The diagonal elements give us the effective eigenvalues in the new basis
        effective_λ = real.(diag(transformed_operator))
    else
        println("not implemented")
        # basis = copy(E_stable)
        # n = size(basis, 2)
        # effective_λ = copy(λ_stable)
        # # Gram-Schmidt with eigenvalue adjustment
        # for k in 1:n
        #     basis[:, k] = basis[:, k] / norm(basis[:, k])
        #     effective_λ[k] *= norm(basis[:, k])^2
        #     for j in (k+1):n
        #         basis[:, j] -= dot(basis[:, j], basis[:, k]) * basis[:, k]
        #         effective_λ[j] -= dot(basis[:, j], basis[:, k]) * effective_λ[k]
        #     end
        # end
    end

    # Compute scaling factors using preserved eigenvalues
    scales = if emphasis == :slow
        1.0 ./ (abs.(effective_λ) .^ power)
    elseif emphasis == :fast
        abs.(effective_λ) .^ power
    else
        ones(length(effective_λ))
    end

    # Handle factor as either single value or vector
    factors = isa(factor, Number) ? [factor] : factor
    points_per_factor = ceil(Int, n_points_needed / length(factors))
    # Precompute dimensions
    n_basis = size(basis, 2)
    dim = length(base_point)
    

    # Pre-allocate memory and constraints
    orthant_mask = isnothing(num_relus) ? base_point .> 0 : 
        base_point[end-(num_relus-1):end] .> 0
    relu_range = isnothing(num_relus) ? (1:dim) : (dim-num_relus+1:dim)
    
    z_start = Vector{Vector{Float64}}()
    valid_count = 0
    for current_factor in factors
       #println("current_factor: $current_factor")
       counter=0
        points_collected = 0
        while points_collected < points_per_factor
            #add counter to stop loop after 2*points_per_factor
            counter += 1
            if counter > 2*points_per_factor
                break
            end
            #coefficients = ((rand(length(idx_stable), batch_size) .* 2 .- 1) .* 
                        #(current_factor))# .* scales)) #./ abs.(λ_stable)
            coefficients = randn(length(idx_stable), batch_size) .* current_factor
            coefficients .*= scales #./ sqrt.(sum(coefficients.^2, dims=1))  # Project onto sphere
            
            perturbations = basis * coefficients
            candidates = base_point .+ perturbations
            
            if !isnothing(num_relus)
                valid_mask = vec(all(candidates[end-(num_relus-1):end, :][orthant_mask, :] .> 0, dims=1) .&
                            all(candidates[end-(num_relus-1):end, :][.!orthant_mask, :] .<= 0, dims=1))
            else
                valid_mask = vec(all(candidates[orthant_mask, :] .> 0, dims=1) .&
                            all(candidates[.!orthant_mask, :] .<= 0, dims=1))
            end
            
            for idx in findall(valid_mask)
                if points_collected >= points_per_factor
                    break
                end
                push!(z_start, Vector(view(candidates, :, idx)))  # Convert to Vector explicitly
                points_collected += 1
            end
        end
    end

    return z_start, basis
end



function propagate_points_until_new_region(A::Matrix, W::Matrix, h::Vector, num_relus::Int,
    initial_points::Vector{Vector{Float64}};
    is_stable::Bool=true,
    max_steps::Int=100,
    min_points::Int=30)
    
    # Convert input to matrix format at start
    current_points = hcat(initial_points...)
    
    # Initialize tracking structures
    n_points = size(current_points, 2)
    active_mask = trues(n_points)
    
    # Precompute initial regions
    if is_stable
        points_and_valid, valid_initial = latent_step_backwards_batch(current_points, A, W, h, num_relus)
        initial_regions = get_region(points_and_valid, num_relus)
        # Update active mask based on initial validity
        active_mask = active_mask .& valid_initial
    else
        initial_regions = get_region(current_points, num_relus)
    end
    
    # Store initial regions for comparison
    point_regions = copy(initial_regions)
    
    # Batch propagation loop
    for _ in 1:max_steps
        # Skip if no active points
        if sum(active_mask) == 0
            break
        end
        
        # Propagate active points
        active_indices = findall(active_mask)
        batch_matrix = current_points[:, active_indices]
        
        # Get next points and validity mask
        local points_and_valid, valid_points
        if is_stable
            points_and_valid, valid_points = latent_step_backwards_batch(batch_matrix, A, W, h, num_relus)
        else
            points_and_valid, valid_points = latent_step_big_float(batch_matrix, A, W, h, num_relus)
        end
        
        # Update active mask to remove invalid points
        active_mask[active_indices[.!valid_points]] .= false
        
        # Continue only with valid points
        valid_active_indices = active_indices[valid_points]
        if isempty(valid_active_indices)
            continue
        end
        
        # Get regions for new points
        new_regions = get_region(points_and_valid, num_relus)
        
        # Update positions and check for region changes
        for (i, idx) in enumerate(valid_active_indices)
            current_points[:, idx] = points_and_valid[:, i]
            
            # If point has entered a new region, deactivate it
            if new_regions[i] != initial_regions[idx]
                active_mask[idx] = false
                point_regions[idx] = new_regions[i]
            end
        end
    end
    
    return current_points, point_regions
end
using Base.Threads
function latent_step_backwards_batch(Z::Matrix{<:Real}, A::Matrix, W::Matrix, h::Vector,num_relus::Int)
    n_dims, n_points = size(Z)
    Z_next = similar(Z)
    D_pool = Set{Int128}()
    valid_points = trues(n_points)  # Track which points are valid
    
    # Process each point in parallel
    @threads for i in 1:n_points
        z = convert(Vector{Float64}, Z[:, i])
        z_back, _ = latent_step_backwards(z, A, W, h,num_relus, D_pool)
        if z_back === nothing
            valid_points[i] = false  # Mark point as invalid
            continue
        end
        Z_next[:, i] = z_back
    end
    
    # Return only valid points
    return Z_next[:, valid_points], valid_points
end

function get_region(points::Matrix{Float64}, num_relus::Int)
    activation_slice = @view points[end-num_relus+1:end, :]
    activations = activation_slice .> 0
    
    # Fix: Use proper broadcasting dimensions
    exponents = 2 .^ (0:num_relus-1)
    regions = sum(activations .* reshape(exponents, :, 1), dims=1)
    return vec(regions)
end



function identify_regions_and_capture_flow(A::Matrix, W::Matrix, h::Vector, num_relus::Int,
    current_points::Matrix{Float64}; 
    is_stable::Bool=true,
    min_points::Int=30)
    
    # Get initial regions for all points
    initial_regions = get_region(current_points, num_relus)
    
    # Initialize dictionary to store results for each region
    region_data = Dict{Int, Dict{Symbol, Any}}()

    # Process each unique region
    for region in unique(initial_regions)
        # Get points in this region
        region_mask = initial_regions .== region
        region_points = current_points[:, region_mask]
        
        # Skip if not enough points in region
        if size(region_points, 2) < min_points
            continue
        end
        
        # Calculate differences between all points in this region
        n_region_points = size(region_points, 2)
        # Create indices for all pairs
        idx_pairs = [(i,j) for i in 1:n_region_points for j in (i+1):n_region_points]
        region_differences = hcat([region_points[:, i] - region_points[:, j] for (i,j) in idx_pairs]...)
        
        # Take one step for all points in the region
        if is_stable
            next_points, valid_points = latent_step_backwards_batch(region_points, A, W, h, num_relus)
        else
            next_points, valid_points = latent_step_big_float(region_points, A, W, h, num_relus)
        end
        
        # Skip if no valid points
        if !any(valid_points)
            continue
        end
        
        # Check which points stayed in the same region
        new_regions = get_region(next_points, num_relus)
        
        # Initialize same region mask with all false
        same_region_mask = falses(n_region_points)
        # Only check regions for valid points
        for i in 1:min(length(valid_points), length(new_regions))
            if valid_points[i] && new_regions[i] == region
                same_region_mask[i] = true
            end
        end
        
        # Initialize flow vectors for all points as nothing
        point_flows = Vector{Union{Nothing, Vector{Float64}}}(undef, n_region_points)
        for i in 1:n_region_points
            point_flows[i] = nothing
        end
        
        # Calculate and store flow vectors for valid points that stayed in the same region
        for i in 1:n_region_points
            if same_region_mask[i]
                point_flows[i] = next_points[:, i] - region_points[:, i]
            end
        end
        
        # Store results for this region
        region_data[region] = Dict(
            :points => region_points,
            :differences => region_differences,
            :flows => point_flows  # Vector of flow vectors (or nothing) for each point
        )
    end
    
    return region_data
end


# function perform_kernel_pca_on_regions(region_data::Dict{Int, Dict{Symbol, Any}}; gamma::Float64=1.0, dimension::Int=10)
#     region_bases = Dict{Int, Dict{Symbol, Any}}()

#     # Define RBF kernel function
#     rbf_kernel(x, y) = exp(-gamma * sum((x .- y).^2))

#     for (region, data) in region_data
#         # Get differences and ensure proper dimensions
#         differences = data[:differences]
#         d = size(data[:points], 1)  # Get original dimension from points
        
#         # Handle empty differences case
#         if size(differences, 2) == 0
#             differences = Matrix{Float64}(undef, d, 0)
#         end

#         # Get valid flow vectors with proper dimensions
#         flows = data[:flows]
#         valid_flows = filter(!isnothing, flows)
#         flow_matrix = if !isempty(valid_flows)
#             hcat(valid_flows...)
#         else
#             Matrix{Float64}(undef, d, 0)  # Maintain d rows even when empty
#         end

#         # Skip if no data after dimension fixes
#         if size(differences, 2) == 0 && size(flow_matrix, 2) == 0
#             continue
#         end

#         # Now safe to combine
#         combined_data = hcat(differences, flow_matrix)
        
#         # Transpose for kernel PCA input (features should be columns)
#         pca_input = Matrix(transpose(combined_data))  # Convert to Matrix to ensure it's not a transpose type
        
#         # Apply Kernel PCA with RBF kernel
#         n_samples = size(pca_input, 1)
#         n_features = min(n_samples, dimension)  # Can't have more components than samples
        
#         # Use KernelPCA from MultivariateStats with RBF kernel
#         # Pass the kernel function directly
#         model = fit(KernelPCA, pca_input; kernel=rbf_kernel, maxoutdim=n_features)
        
#         # Get the transformed data and calculate explained variance
#         transformed = MultivariateStats.transform(model, pca_input)
        
#         # Get eigenvalues if available or create placeholder
#         evals = try
#             MultivariateStats.eigvals(model)
#         catch
#             ones(n_features) ./ n_features
#         end
        
#         # Normalize eigenvalues to get explained variance ratio
#         explained_var = evals / sum(evals)
        
#         region_bases[region] = Dict(
#             :kpca_model => model,
#             :transformed_data => transformed,
#             :explained_variance => explained_var,
#             :n_differences => size(differences, 2),
#             :n_flows => size(flow_matrix, 2),
#             :gamma => gamma
#         )
#     end
    
#     return region_bases
# end



# data=npzread("data/Duffing_FULL.npy")
# model_path = "data/Duffing_scaling_test_006/checkpoints/model_5000.bson"
# m, O = load_model(model_path)

# A=diagm(m.A)
# W=m.W
# h=m.h
# num_relus=m.n
# dims=size(A,1)


# res=find_cycles(A,W,h,num_relus,1,outer_loop_iterations=500,inner_loop_iterations=500,PLRNN=SCYFI.ALRNN())

# println(length(res[2][1]))
# id_stable1=2
# id_stable2=3
# id_saddle=1
# println(all.(abs.(res[2][1][id_stable1]).<1))
# println(all.(abs.(res[2][1][id_stable2]).<1))
# println(all.(abs.(res[2][1][id_saddle]).<1))

# D= Diagonal(vcat(ones(dims-num_relus), res[1][1][id_saddle][1][end-(num_relus-1):end] .> 0))
# e = (A + W * D) 
# F = eigen(e) 
# idx_stable = findall(abs.(F.values) .< 1)
# idx_unstable = findall(abs.(F.values) .> 1)
# regions=[]

# reg=get_region(reshape(Float64.(res[1][1][id_saddle][1]),:,1),num_relus)
# push!(regions,reg)

# points,basis= initialize_on_manifold_basis(real(F.vectors),res[1][1][id_saddle][1],idx_stable,real.(F.values[idx_stable]);basis_type=:orthonormal,num_relus=num_relus,factor=[0.1,1,10,100],n_points_needed=1000,emphasis=:fast,power=4.0)
# initial_points = [Float64.(p) for p in points]
# points_matrix = reduce(hcat, initial_points) 
# new_points1,regions=propagate_points_until_new_region(A, W, h, num_relus, initial_points,max_steps=10)
# flow_data1 = identify_regions_and_capture_flow(A, W, h, num_relus, new_points1)

# # Perform PCA analysis on regions
# pca_results1 = perform_pca_on_regions1(flow_data1)

# # Initialize manifolds in each new region
# region_manifolds = Dict{Int, Dict{Symbol, Any}}()
# for (region, data) in flow_data1
#     if !region in regions
#         push!(regions,region)
#         # Skip if insufficient points
#         if size(data[:points], 2) < 10
#             continue
#         end
#         println(data[:points][:,1])
#         # Use mean point as fixed point for the region
#         fixed_point = data[:points][:,1]
#         println(Matrix(	pca_results1[region][:basis]))
#         points_region, basis_region = initialize_on_manifold_basis(
#             Matrix(pca_results1[region][:basis]),
#             fixed_point,
#             collect(1:size(pca_results1[region][:basis],2)),
#             ones(size(pca_results1[region][:basis],2));
#             basis_type=:orthonormal,
#             num_relus=num_relus,
#             factor=[0.1, 1.0],
#             n_points_needed=500,
#             emphasis=:fast,
#             power=2.0
#         )
#         initial_points = [Float64.(p) for p in points_region]
#         points_matrix = reduce(hcat, initial_points) 
#         new_points1,regions=propagate_points_until_new_region(A, W, h, num_relus, initial_points,max_steps=10)
#         #only continue for new regions that are not in

#         flow_data1 = identify_regions_and_capture_flow(A, W, h, num_relus, new_points1)
#         pca_results2 = perform_kernel_pca_on_regions(flow_data1)
        
#     end
# end




# # Calculate eigenvalues and eigenvectors for the saddle point
# D = Diagonal(vcat(ones(dims-num_relus), res[1][1][id_saddle][1][end-(num_relus-1):end] .> 0))
# e = (A + W * D)
# F = eigen(e)
# idx_stable = findall(abs.(F.values) .< 1)
# idx_unstable = findall(abs.(F.values) .> 1)

# # Initialize data structures to track regions and results
# all_regions = Dict{Int, Dict{Symbol, Any}}()
# visited_regions = Set{Int}()
# current_regions_to_process = Set{Int}()
# region_pca_results = Dict{Int, Any}()
# all_points = Vector{Vector{Float64}}()

# # Start with the saddle point region
# initial_region = get_region(reshape(Float64.(res[1][1][id_saddle][1]), :, 1), num_relus)
# push!(visited_regions, initial_region[1])
# push!(current_regions_to_process, initial_region[1])

# # Initialize the first manifold at the saddle point
# initial_points, initial_basis = initialize_on_manifold_basis(
#     real(F.vectors),
#     res[1][1][id_saddle][1],
#     idx_stable,
#     real.(F.values[idx_stable]);
#     basis_type=:orthonormal,
#     num_relus=num_relus,
#     factor=[0.1, 1, 10, 100],
#     n_points_needed=1000,
#     emphasis=:fast,
#     power=4.0
# )

# all_regions[initial_region[1]] = Dict{Symbol, Any}(
#     :fixed_point => res[1][1][id_saddle][1],
#     :basis => real(F.vectors[:, idx_stable]),
#     :eigenvalues => real.(F.values[idx_stable]),
#     :points => initial_points
# )
# append!(all_points, initial_points)

# # Main exploration loop
# has_new_regions = true
# has_new_regions && length(visited_regions) < 4
# while has_new_regions && length(visited_regions) < 4
#     has_new_regions = false
#     next_regions_to_process = Set{Int}()
#     println("current_regions_to_process",current_regions_to_process)
#     # Process all regions in the current batch
#     for current_region in current_regions_to_process
#         println("Exploring region: ", current_region)
        
#         # Get points from the current region
#         current_points = all_regions[current_region][:points]
        
#         # Propagate points to find new regions
#         new_points, discovered_regions = propagate_points_until_new_region(
#             A, W, h, num_relus, current_points, max_steps=100
#         )
        
#         # Convert matrix to vector of vectors before appending
#         new_points_vec = [new_points[:, i] for i in 1:size(new_points, 2)]
        
#         # Add new points to our collection
#         append!(all_points, new_points_vec)
        
#         # Process flow data for all points
#         flow_data = identify_regions_and_capture_flow(A, W, h, num_relus, new_points)
        
#         # Perform PCA on each region in the flow data
#         pca_results =  perform_pca_on_regions1(flow_data)
#         println(pca_results)
#         # Process each region found
#         for (region, data) in flow_data
#             # Skip if we've already visited this region
#             if region in visited_regions
#                 continue
#             end
            
#             # We found a new region!
#             has_new_regions = true
            
#             # Mark as visited and add to next batch to process
#             push!(visited_regions, region)
#             push!(next_regions_to_process, region)
            
#             # Store PCA results
#             region_pca_results[region] = pca_results[region]
            
#             # Skip if insufficient points
#             if size(data[:points], 2) < 10
#                 println("Region $region has insufficient points ($(size(data[:points], 2))). Skipping.")
#                 continue
#             end
            
#             # Use first point as fixed point for the region
#             fixed_point = data[:points][:, 1]
#             println("Point for region $region: ", fixed_point)
#             println(pca_results[region][:basis])
#             # Initialize manifold in the new region using PCA basis
#             region_basis = Matrix(pca_results[region][:basis])
#             points_region, basis_region = initialize_on_manifold_basis(
#                 region_basis,
#                 fixed_point,
#                 collect(1:size(region_basis, 2)),
#                 ones(size(region_basis, 2));
#                 basis_type=:orthonormal,
#                 num_relus=num_relus,
#                 factor=[0.1, 1.0,10],
#                 n_points_needed=800,
#                 emphasis=:fast,
#                 power=2.0
#             )
            
#             # Store region information
#             all_regions[region] = Dict{Symbol, Any}(
#                 :fixed_point => fixed_point,
#                 :basis => basis_region,
#                 :points => points_region
#             )
            
#             # Add the new points to our collection
#             append!(all_points, points_region)
#         end
#     end
    
#     # Update regions to process for next iteration
#     current_regions_to_process = next_regions_to_process
# end

# # Final summary
# println("Exploration complete.")
# println("Termination reason: ", length(visited_regions) >= 4 ? "All 4 regions found" : "No new regions discovered")
# println("Visited regions: ", visited_regions)
# println("Total number of regions found: ", length(visited_regions))
# println("Total number of points: ", length(all_points))



"""

WITH FUNCTION CALL

#
"""

function compute_stable_manifold(res, A, W, h, num_relus, id_saddle; max_steps=100, n_initial_points=1000, n_region_points=800, target_regions=nothing)
    """
    Compute the stable manifold of a saddle point across all reachable regions.
    
    Parameters:
    - res: Results from find_cycles function
    - A, W, h: Model parameters
    - num_relus: Number of ReLU units
    - id_saddle: Index of the saddle point
    - max_steps: Maximum number of steps for propagation
    - n_initial_points: Number of points for initial manifold
    - n_region_points: Number of points for region manifolds
    - target_regions: Optional list of region IDs to consider. If provided, 
                      only these regions will be explored/propagated.
    
    Returns:
    - Dict containing all regions, points, and analysis results
    """
    dims = size(A, 1)
    
    # Calculate eigenvalues and eigenvectors for the saddle point
    D = Diagonal(vcat(ones(dims-num_relus), res[1][1][id_saddle][1][end-(num_relus-1):end] .> 0))
    e = (A + W * D)
    F = eigen(e)
    idx_stable = findall(abs.(F.values) .< 1)
    idx_unstable = findall(abs.(F.values) .> 1)
    #println(length(idx_stable))
    # Initialize data structures to track regions and results
    all_regions = Dict{Int, Dict{Symbol, Any}}()
    visited_regions = Set{Int}()
    current_regions_to_process = Set{Int}()
    region_pca_results = Dict{Int, Any}()
    all_points = Vector{Vector{Float64}}()

    # Start with the saddle point region
    initial_region = get_region(reshape(Float64.(res[1][1][id_saddle][1]), :, 1), num_relus)
    push!(visited_regions, initial_region[1])
    push!(current_regions_to_process, initial_region[1])

    # Initialize the first manifold at the saddle point
    initial_points, initial_basis = initialize_on_manifold_basis(
        real(F.vectors),
        res[1][1][id_saddle][1],
        idx_stable,
        real.(F.values[idx_stable]);
        basis_type=:orthonormal,
        num_relus=num_relus,
        factor=[0.1, 1,5,10],
        n_points_needed=n_initial_points,
        emphasis=:fast,
        power=4.0
    )

    all_regions[initial_region[1]] = Dict{Symbol, Any}(
        :fixed_point => res[1][1][id_saddle][1],
        :basis => real(F.vectors[:, idx_stable]),
        :eigenvalues => real.(F.values[idx_stable]),
        :points => initial_points
    )
    append!(all_points, initial_points)

    # Main exploration loop
    has_new_regions = true
    while has_new_regions && length(visited_regions) < 2^num_relus
        has_new_regions = false
        next_regions_to_process = Set{Int}()
        
        # Process all regions in the current batch
        for current_region in current_regions_to_process
            #println("Exploring region: ", current_region)
            
            # Get points from the current region
            current_points = all_regions[current_region][:points]
            
            # Propagate points to find new regions
            new_points, discovered_regions = propagate_points_until_new_region(
                A, W, h, num_relus, current_points, max_steps=max_steps,is_stable=true
            )
            
            # Convert matrix to vector of vectors if needed
            if isa(new_points, Matrix)
                new_points_vec = [new_points[:, i] for i in 1:size(new_points, 2)]
            else
                new_points_vec = new_points
            end
            
            # Add new points to our collection
            append!(all_points, new_points_vec)
            
            # Process flow data for all points
            flow_data = identify_regions_and_capture_flow(A, W, h, num_relus, new_points,is_stable=true)
            
            # Perform PCA on each region in the flow data
            pca_results = perform_pca_on_regions1(flow_data)
            
            # Process each region found
            for (region, data) in flow_data
                # Skip if we've already visited this region
                if region in visited_regions
                    continue
                end
                
                # Skip if target_regions is provided and this region is not in the list
                if !isnothing(target_regions) && !(region in target_regions)
                    println("Region $region found but not in target_regions list. Skipping propagation.")
                    # Still mark as visited to avoid processing it again
                    push!(visited_regions, region)
                    continue
                end
                
                # We found a new region!
                has_new_regions = true
                
                # Mark as visited and add to next batch to process
                push!(visited_regions, region)
                push!(next_regions_to_process, region)
                
                # Store PCA results
                region_pca_results[region] = pca_results[region]
                
                # Skip if insufficient points
                if size(data[:points], 2) < 10
                    println("Region $region has insufficient points ($(size(data[:points], 2))). Skipping.")
                    continue
                end
                
                # Use first point as fixed point for the region
                fixed_point = data[:points][:, 1]
               # println("Point for region $region: ", fixed_point)
                
                # Initialize manifold in the new region using PCA basis
                region_basis = Matrix(pca_results[region][:basis])[:, 1:dims-1]

                println(size(region_basis))
                points_region, basis_region = initialize_on_manifold_basis(
                    region_basis,
                    fixed_point,
                    collect(1:size(region_basis, 2)),
                    ones(size(region_basis, 2));
                    basis_type=:orthonormal,
                    num_relus=num_relus,
                    factor=[0.1, 1.0, 10],
                    n_points_needed=n_region_points,
                    emphasis=:fast,
                    power=2.0
                )
                
                # Store region information
                all_regions[region] = Dict{Symbol, Any}(
                    :fixed_point => fixed_point,
                    :basis => basis_region,
                    :points => points_region
                )
                
                # Add the new points to our collection
                append!(all_points, points_region)
            end
        end
        
        # Update regions to process for next iteration
        current_regions_to_process = next_regions_to_process
    end

    # Create final results structure
    results = Dict{Symbol, Any}(
        :regions => all_regions,
        :visited_regions => visited_regions,
        :region_pca_results => region_pca_results,
        :all_points => all_points,
        :saddle_point => res[1][1][id_saddle][1],
        :eigenvalues => F.values,
        :eigenvectors => F.vectors,
        :stable_indices => idx_stable,
        :unstable_indices => idx_unstable,
        :termination_reason => length(visited_regions) >= 2^num_relus ? "All 4 regions found" : "No new regions discovered"
    )
    
    # Print summary
    println("Exploration complete.")
    println("Termination reason: ", results[:termination_reason])
    println("Visited regions: ", visited_regions)
    println("Total number of regions found: ", length(visited_regions))
    println("Total number of points: ", length(all_points))
    
    return results
end


"""
===============================================================================
Runtime Scaling
===============================================================================
"""
runtime_list = []
std_list = []
M_list = []
"""
-------------------------------------------------------------------------------
P=2
-------------------------------------------------------------------------------
"""
data = npzread("data/Duffing_FULL.npy")
model_path = "data/Scaling_Duffing2/P_2.bson"

#model_path = "data/test/model_250.bson"

m, O = load_model(model_path)
A = diagm(m.A)
W = m.W
h = m.h
num_relus = m.n
dims = size(A,1)
plo_data=plot()
for i = 1:30
    plot!(plo_data,data[:,1,i],data[:,2,i],color="blue", label=i==1 ? "Original data" : "")
end
#display(plo_data)
target_regions_=[]
for i =1:size(data,3)
    z1=init_state(O,data[1,:,i])	
    model_trajectories=generate(m,z1+randn(dims)*0.01,1000)
    #get all unique regions in the model trajectory
    regions=get_region(Float64.(model_trajectories'),num_relus)
    #println(regions)
    unique_regions=unique(regions)
    println(unique_regions)
    push!(target_regions_,unique_regions)
    plot!(plo_data,model_trajectories[:,1],model_trajectories[:,2],color="red", label=i==1 ? "Model trajectories" : "")
end
target_regions=unique(reduce(vcat,target_regions_))
display(plo_data)


res = find_cycles(A, W, h, num_relus, 1, outer_loop_iterations=500, inner_loop_iterations=500, PLRNN=SCYFI.ALRNN(),get_pool_from_traj=true,len_trajectories=100,num_trajectories=10,search_space=[-50,50])
#res2 = find_cycles(A, W, h, num_relus, 1, outer_loop_iterations=500, inner_loop_iterations=500)#, PLRNN=SCYFI.ALRNN(),get_pool_from_traj=true,len_trajectories=100,num_trajectories=10,search_space=[-5000,5000])

# Verify stability properties
println(length(res[2][1]))
id_stable1 = 2
id_stable2 = 1
id_saddle = 3
println(all.(abs.(res[2][1][id_stable1]) .< 1))
println(all.(abs.(res[2][1][id_stable2]) .< 1))
println(all.(abs.(res[2][1][id_saddle]) .< 1))

# Simple timing
#result = @benchmark compute_stable_manifold(res, A, W, h, num_relus, id_saddle, n_initial_points=500, n_region_points=500) samples=5 evals=1

bench_params = BenchmarkTools.Parameters(
    samples = 5,     # Force exactly 5 samples
    evals = 1,       # 1 evaluation per sample
    seconds = 6000,   # Allow up to 10 minutes total
    gcsample = true  # Track garbage collection
)

# Ru
# Define the function to benchmark
function run_benchmark()
    # Create benchmarkable object
    b = @benchmarkable compute_stable_manifold(
        res, A, W, h, num_relus, id_saddle, 
        n_initial_points=1000, n_region_points=1000, target_regions=target_regions
    )
    
    # Tune the parameters
    tuned = tune!(b)
    
    # Run the benchmark with our custom parameters
    return run(tuned; samples=5, evals=1, seconds=600)
end

# Run the benchmark
benchmark_result = run_benchmark()

println("Mean execution time: $(Statistics.mean(benchmark_result.times) / 1e9) seconds") # 455.62s for 1000 inits
println("Standard deviation: $(Statistics.std(benchmark_result.times) / 1e9) seconds") ## 37.88s for 1000

# add runtime result to runtime list
push!(runtime_list, Statistics.mean(benchmark_result.times) / 1e9)
push!(std_list, Statistics.std(benchmark_result.times) / 1e9)
push!(M_list, dims)



"""
-------------------------------------------------------------------------------
P=4
-------------------------------------------------------------------------------
"""
data = npzread("data/Duffing_FULL.npy")
model_path = "data/Scaling_Duffing2/P_4.bson"

#model_path = "data/test/model_250.bson"

m, O = load_model(model_path)
A = diagm(m.A)
W = m.W
h = m.h
num_relus = m.n
dims = size(A,1)
plo_data=plot()
for i = 1:30
    plot!(plo_data,data[:,1,i],data[:,2,i],color="blue", label=i==1 ? "Original data" : "")
end
#display(plo_data)
target_regions_=[]
for i =1:size(data,3)
    z1=init_state(O,data[1,:,i])	
    model_trajectories=generate(m,z1+randn(dims)*0.01,1000)
    #get all unique regions in the model trajectory
    regions=get_region(Float64.(model_trajectories'),num_relus)
    #println(regions)
    unique_regions=unique(regions)
    println(unique_regions)
    push!(target_regions_,unique_regions)
    plot!(plo_data,model_trajectories[:,1],model_trajectories[:,2],color="red", label=i==1 ? "Model trajectories" : "")
end
target_regions=unique(reduce(vcat,target_regions_))
display(plo_data)


res = find_cycles(A, W, h, num_relus, 1, outer_loop_iterations=500, inner_loop_iterations=500, PLRNN=SCYFI.ALRNN(),get_pool_from_traj=true,len_trajectories=100,num_trajectories=10,search_space=[-50,50])

# Verify stability properties
println(length(res[2][1]))
id_stable1 = 3
id_stable2 = 2
id_saddle = 1
println(all.(abs.(res[2][1][id_stable1]) .< 1))
println(all.(abs.(res[2][1][id_stable2]) .< 1))
println(all.(abs.(res[2][1][id_saddle]) .< 1))

# Simple timing
#result = @benchmark compute_stable_manifold(res, A, W, h, num_relus, id_saddle, n_initial_points=500, n_region_points=500) samples=5 evals=1

bench_params = BenchmarkTools.Parameters(
    samples = 5,     # Force exactly 5 samples
    evals = 1,       # 1 evaluation per sample
    seconds = 60000,   # Allow up to 10 minutes total
    gcsample = true  # Track garbage collection
)

# Ru
# Define the function to benchmark
function run_benchmark()
    # Create benchmarkable object
    b = @benchmarkable compute_stable_manifold(
        res, A, W, h, num_relus, id_saddle, 
        n_initial_points=1000, n_region_points=1000, target_regions=target_regions
    )
    
    # Tune the parameters
    tuned = tune!(b)
    
    # Run the benchmark with our custom parameters
    return run(tuned; samples=5, evals=1, seconds=600)
end

# Run the benchmark
benchmark_result = run_benchmark()

println("Mean execution time: $(Statistics.mean(benchmark_result.times) / 1e9) seconds")#107.18 for 1000
println("Standard deviation: $(Statistics.std(benchmark_result.times) / 1e9) seconds") #24,95s for 1000

# add runtime result to runtime list
push!(runtime_list, Statistics.mean(benchmark_result.times) / 1e9)
push!(std_list, Statistics.std(benchmark_result.times) / 1e9)
push!(M_list, dims)



"""
-------------------------------------------------------------------------------
P=8
-------------------------------------------------------------------------------
"""
model_path = "data/Scaling_Duffing/P8_001/checkpoints/model_1000.bson"
m, O = load_model(model_path)
A = diagm(m.A)
W = m.W
h = m.h
num_relus = m.n
dims = size(A,1)
plo_data=plot()
for i = 1:30
    plot!(plo_data,data[:,1,i],data[:,2,i],color="blue", label=i==1 ? "Original data" : "")
end
#display(plo_data)
target_regions_=[]
for i =1:size(data,3)
    z1=init_state(O,data[1,:,i])	
    model_trajectories=generate(m,z1+randn(dims)*0.01,1000)
    #get all unique regions in the model trajectory
    regions=get_region(Float64.(model_trajectories'),num_relus)
    #println(regions)
    unique_regions=unique(regions)
    println(unique_regions)
    push!(target_regions_,unique_regions)
    plot!(plo_data,model_trajectories[:,1],model_trajectories[:,2],color="red", label=i==1 ? "Model trajectories" : "")
end
target_regions=unique(reduce(vcat,target_regions_))
display(plo_data)
res = find_cycles(A, W, h, num_relus, 1, outer_loop_iterations=500, inner_loop_iterations=500, PLRNN=SCYFI.ALRNN())

# Verify stability properties
println(length(res[2][1]))
id_stable1 =2
id_stable2 = 3
id_saddle = 1
println(all.(abs.(res[2][1][id_stable1]) .< 1))
println(all.(abs.(res[2][1][id_stable2]) .< 1))
println(all.(abs.(res[2][1][id_saddle]) .< 1))


# bench_params = BenchmarkTools.Parameters(
#     samples = 5,     # Force exactly 5 samples
#     evals = 1,       # 1 evaluation per sample
#     seconds = 600,   # Allow up to 10 minutes total
#     gcsample = true  # Track garbage collection
# )

# Ru
# Define the function to benchmark
function run_benchmark()
    # Create benchmarkable object
    b = @benchmarkable compute_stable_manifold(
        res, A, W, h, num_relus, id_saddle, 
        n_initial_points=1000, n_region_points=1000, target_regions=target_regions
    )
    
    # Tune the parameters
    tuned = tune!(b)
    
    # Run the benchmark with our custom parameters
    return run(tuned; samples=5, evals=1, seconds=600)
end

# Run the benchmark
benchmark_result = run_benchmark()

println("Mean execution time: $(Statistics.mean(benchmark_result.times) / 1e9) seconds") #223,59s for 500 inits #174.1 for 1000
println("Standard deviation: $(Statistics.std(benchmark_result.times) / 1e9) seconds")#11.2 for 500 inits #16.14s for 1000

# add runtime result to runtime list
push!(runtime_list, Statistics.mean(benchmark_result.times) / 1e9)
push!(std_list, Statistics.std(benchmark_result.times) / 1e9)
push!(M_list, dims)



# #pop last element from runtime list
# pop!(runtime_list)
# pop!(std_list)
# pop!(M_list)

"""
-------------------------------------------------------------------------------
P=16
-------------------------------------------------------------------------------
"""
model_path = "data/Scaling_Duffing/model_Scaling3_P16_run26_epoch100.bson"
data=npzread("data/Duffing_FULL.npy")
m, O = load_model(model_path)
A = diagm(m.A)
W = m.W
h = m.h
num_relus = m.n
dims = size(A,1)
plo_data=plot()
for i = 1:30
    plot!(plo_data,data[:,1,i],data[:,2,i],color="blue", label=i==1 ? "Original data" : "")
end
#display(plo_data)
target_regions_=[]
for i =1:size(data,3)
    z1=init_state(O,data[1,:,i])	
    model_trajectories=generate(m,z1+randn(dims)*0.01,1000)
    #get all unique regions in the model trajectory
    regions=get_region(Float64.(model_trajectories'),num_relus)
    #println(regions)
    unique_regions=unique(regions)
    println(unique_regions)
    push!(target_regions_,unique_regions)
    plot!(plo_data,model_trajectories[:,1],model_trajectories[:,2],color="red", label=i==1 ? "Model trajectories" : "")
end
target_regions=unique(reduce(vcat,target_regions_))
display(plo_data)
res = find_cycles(A, W, h, num_relus, 1, outer_loop_iterations=500, inner_loop_iterations=500, PLRNN=SCYFI.ALRNN())

# Verify stability properties
println(length(res[2][1]))
id_stable1 =2
id_stable2 = 1
id_saddle = 2
println(all.(abs.(res[2][1][id_stable1]) .< 1))
println(all.(abs.(res[2][1][id_stable2]) .< 1))
println(all.(abs.(res[2][1][id_saddle]) .< 1))


# bench_params = BenchmarkTools.Parameters(
#     samples = 5,     # Force exactly 5 samples
#     evals = 1,       # 1 evaluation per sample
#     seconds = 600,   # Allow up to 10 minutes total
#     gcsample = true  # Track garbage collection
# )

# Ru
# Define the function to benchmark
function run_benchmark()
    # Create benchmarkable object
    b = @benchmarkable compute_stable_manifold(
        res, A, W, h, num_relus, id_saddle, 
        n_initial_points=1000, n_region_points=1000, target_regions=target_regions
    )
    
    # Tune the parameters
    tuned = tune!(b)
    
    # Run the benchmark with our custom parameters
    return run(tuned; samples=5, evals=1, seconds=600)
end

# Run the benchmark
benchmark_result = run_benchmark()

println("Mean execution time: $(Statistics.mean(benchmark_result.times) / 1e9) seconds")#118,18
println("Standard deviation: $(Statistics.std(benchmark_result.times) / 1e9) seconds")#18.52

# add runtime result to runtime list
push!(runtime_list, Statistics.mean(benchmark_result.times) / 1e9)
push!(std_list, Statistics.std(benchmark_result.times) / 1e9)
push!(M_list, dims)



"""
-------------------------------------------------------------------------------
P=32
-------------------------------------------------------------------------------
"""
model_path = "data/Scaling_Duffing/model_Scaling3_P32_run7_epoch100.bson"
data=npzread("data/Duffing_FULL.npy")
m, O = load_model(model_path)
A = diagm(m.A)
W = m.W
h = m.h
num_relus = m.n
dims = size(A,1)
plo_data=plot()
for i = 1:30
    plot!(plo_data,data[:,1,i],data[:,2,i],color="blue", label=i==1 ? "Original data" : "")
end
#display(plo_data)

target_regions_=[]
for i =1:size(data,3)
    z1=init_state(O,data[1,:,i])	
    model_trajectories=generate(m,z1+randn(dims)*0.05,1000)
    #get all unique regions in the model trajectory
    regions=get_region(Float64.(model_trajectories'),num_relus)
    #println(regions)
    unique_regions=unique(regions)
    println(unique_regions)
    push!(target_regions_,unique_regions)
    plot!(plo_data,model_trajectories[:,1],model_trajectories[:,2],color="red", label=i==1 ? "Model trajectories" : "")
end
target_regions=unique(reduce(vcat,target_regions_))
display(plo_data)
res = find_cycles(A, W, h, num_relus, 1, outer_loop_iterations=500, inner_loop_iterations=500, PLRNN=SCYFI.ALRNN())

# Verify stability properties
println(length(res[2][1]))
id_stable1 =3
id_stable2 = 1
id_saddle = 2
println(all.(abs.(res[2][1][id_stable1]) .< 1))
println(all.(abs.(res[2][1][id_stable2]) .< 1))
println(all.(abs.(res[2][1][id_saddle]) .< 1))


# bench_params = BenchmarkTools.Parameters(
#     samples = 5,     # Force exactly 5 samples
#     evals = 1,       # 1 evaluation per sample
#     seconds = 600,   # Allow up to 10 minutes total
#     gcsample = true  # Track garbage collection
# )

# Ru
# Define the function to benchmark
function run_benchmark()
    # Create benchmarkable object
    b = @benchmarkable compute_stable_manifold(
        res, A, W, h, num_relus, id_saddle, 
        n_initial_points=1000, n_region_points=1000, target_regions=target_regions
    )
    
    # Tune the parameters
    tuned = tune!(b)
    
    # Run the benchmark with our custom parameters
    return run(tuned; samples=5, evals=1, seconds=6000)
end

# Run the benchmark
benchmark_result = run_benchmark()

println("Mean execution time: $(Statistics.mean(benchmark_result.times) / 1e9) seconds")
println("Standard deviation: $(Statistics.std(benchmark_result.times) / 1e9) seconds")

# add runtime result to runtime list
push!(runtime_list, Statistics.mean(benchmark_result.times) / 1e9)
push!(std_list, Statistics.std(benchmark_result.times) / 1e9)
push!(M_list, dims)


"""
-------------------------------------------------------------------------------
M=50
-------------------------------------------------------------------------------
"""
model_path = "data/Scaling_Duffing/M50_012/checkpoints/model_500.bson"
m, O = load_model(model_path)
A = diagm(m.A)
W = m.W
h = m.h
num_relus = m.n
dims = size(A,1)
res = find_cycles(A, W, h, num_relus, 1, outer_loop_iterations=500, inner_loop_iterations=500, PLRNN=SCYFI.ALRNN())

# Verify stability properties
println(length(res[2][1]))
id_stable1 =2
id_stable2 = 1
id_saddle = 3
println(all.(abs.(res[2][1][id_stable1]) .< 1))
println(all.(abs.(res[2][1][id_stable2]) .< 1))
println(all.(abs.(res[2][1][id_saddle]) .< 1))


# bench_params = BenchmarkTools.Parameters(
#     samples = 5,     # Force exactly 5 samples
#     evals = 1,       # 1 evaluation per sample
#     seconds = 600,   # Allow up to 10 minutes total
#     gcsample = true  # Track garbage collection
# )

# Ru
# Define the function to benchmark
function run_benchmark()
    # Create benchmarkable object
    b = @benchmarkable compute_stable_manifold(
        res, A, W, h, num_relus, id_saddle, 
        n_initial_points=1000, n_region_points=1000, target_regions=target_regions
    )
    
    # Tune the parameters
    tuned = tune!(b)
    
    # Run the benchmark with our custom parameters
    return run(tuned; samples=5, evals=1, seconds=600)
end

# Run the benchmark
benchmark_result = run_benchmark()

println("Mean execution time: $(Statistics.mean(benchmark_result.times) / 1e9) seconds")
println("Standard deviation: $(Statistics.std(benchmark_result.times) / 1e9) seconds")

# add runtime result to runtime list
push!(runtime_list, Statistics.mean(benchmark_result.times) / 1e9)
push!(std_list, Statistics.std(benchmark_result.times) / 1e9)
push!(M_list, dims)




"""
-------------------------------------------------------------------------------
Plotting
-------------------------------------------------------------------------------
"""

#plot runtime scaling
using Plots
using LaTeXStrings
P_list=[2,4,8,16,32]

runtime_list_P=[13.33,107.18,174.1,118.18,135]
std_list_P=[0.95,24.95,16.14,18.52,174]
plo=plot(P_list, runtime_list_P,yerr=std_list_P,yscale=:log10,ylims=(1,1e10),marker=:circle,linewidth=5,markersize=6,xtickfont=font(15), 
ytickfont=font(15),xguidefontsize=17,yguidefontsize=17,legendfont=font(15),margin=7Plots.mm,xlabel="ReLU units (P)",ylabel="Runtime (seconds)",legend=:topleft,legendfontsize=15,label="Our Method")

#add a line from x=0 to x=50 with y=2^M
plot!([0,2,4,8,16,32], 2.0.^[0,2,4,8,16,32], linewidth=2, color=:red, linestyle=:dash,label=L"2^P")

savefig(plo,"data/Scaling_Duffing/runtime_scaling_P.png")
savefig(plo,"data/Scaling_Duffing/runtime_scaling.svg")

display(plo)
#174.1 for 1000
