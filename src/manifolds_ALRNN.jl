# ---------------------------
# Manifold-Related Functions
# ---------------------------


"""
    find_pca_dimension(X; variance_threshold=0.95)

Perform PCA on data matrix `X` (points in rows) and return a tuple with:
- The number of principal components required to reach the given variance threshold
- The PCA basis vectors (columns)
- The plane normal (eigenvector corresponding to the smallest eigenvalue)
- The line direction (eigenvector corresponding to the largest eigenvalue)
"""
function find_pca_dimension(
    X::Matrix{<:Real}; 
    variance_threshold::Float64 = 0.95
)
    # Convert to Float64 and remove invalid rows/columns
    Xfloat = Matrix{Float64}(X)
    
    # Filter out rows with any NaN/Inf values
    valid_rows = mapslices(row -> all(isfinite.(row)), Xfloat, dims=2)[:]
    Xfloat = Xfloat[valid_rows, :]
    
    # Check if we have enough data after filtering
    if size(Xfloat, 1) < 2 || size(Xfloat, 2) < 1
        @warn "Insufficient valid data for PCA (shape $(size(Xfloat)))"
        return 0, zeros(size(Xfloat, 2), 0), zeros(size(Xfloat, 2)), zeros(size(Xfloat, 2))
    end

    meanX = mean(Xfloat, dims=1)
    Xcentered = Xfloat .- meanX

    # Handle zero variance columns with better noise injection
    col_vars = var(Xcentered, dims=1)
    zero_var_cols = findall(col_vars .== 0)
    if !isempty(zero_var_cols)
        @warn "Zero variance in columns $zero_var_cols, adding scaled noise"
        for col in zero_var_cols
            # Add noise proportional to other columns' variances
            scale = maximum(col_vars) > 0 ? sqrt(maximum(col_vars)) : 1e-6
            Xcentered[:, col] .= randn(size(Xcentered, 1)) .* scale .* 1e-3
        end
    end

    # Initialize S to empty array
    S = Float64[]
    
    try
        U, S, Vt = svd(Xcentered)
    catch e
        @warn "SVD failed: $e"
        return 0, zeros(size(Xcentered, 2), 0), zeros(size(Xcentered, 2)), zeros(size(Xcentered, 2))
    end

    # Check if S is valid after SVD
    if isempty(S)
        @warn "SVD returned empty singular values"
        return 0, zeros(size(Xcentered, 2), 0), zeros(size(Xcentered, 2)), zeros(size(Xcentered, 2))
    end

    total_variance = sum(S.^2)
    var_explained = cumsum(S.^2) ./ total_variance
    k_opt = findfirst(x -> x >= variance_threshold, var_explained)
    k_opt = something(k_opt, length(S))

    # Use SVD-based covariance for numerical stability
    cov_matrix = (Vt' * Diagonal(S.^2) * Vt) ./ (size(Xcentered, 1) - 1)
    
    # Final safety check before eigen decomposition
    if any(!isfinite, cov_matrix)
        @error "Covariance matrix contains invalid values after cleaning"
        return k_opt, Vt', zeros(size(cov_matrix, 1)), zeros(size(cov_matrix, 1))
    end

    eigvals, eigvecs = eigen(cov_matrix)
    plane_normal = eigvecs[:, argmin(eigvals)]
    line_direction = eigvecs[:, argmax(eigvals)]
    
    return k_opt, Vt', plane_normal, line_direction
end

"""
    analyze_clustered_pca(X; distance_threshold=0.05, min_neighbors=1, variance_threshold=0.90)

Perform DBSCAN clustering on the rows of `X` and then, for clusters with enough points,
apply PCA. Returns an array of results for each qualifying cluster.
"""
function analyze_clustered_pca(X::Matrix{<:Real}; 
    distance_threshold::Float64 = 0.05, 
    min_neighbors::Int = 1,
    variance_threshold::Float64 = 0.90)
    
    n_points, n_features = size(X)
    X_for_dbscan = transpose(X)  # DBSCAN expects points as columns
    clusters = dbscan(X_for_dbscan, distance_threshold; min_neighbors=min_neighbors)
    cluster_ids = sort(unique(clusters.assignments))
    res = []
    for cluster_id in cluster_ids
        cluster_id == 0 && continue  # skip noise
        cluster_mask = clusters.assignments .== cluster_id
        cluster_points = X[cluster_mask, :]
        n_cluster_points = size(cluster_points, 1)
        if n_cluster_points > 40
            pca_dim, basis_vecs, plane_normal, line_direction = find_pca_dimension(cluster_points, variance_threshold=variance_threshold)
            push!(res, [pca_dim, basis_vecs, plane_normal, line_direction, cluster_points, n_cluster_points])
        end
    end
    return res
end

"""
    filter_by_points(data, N)

Filter the dictionary `data` (mapping integers to arrays of points) to only include entries with more than N points.
"""
function filter_by_points(data::Dict{Int64, Vector{Any}}, N::Int)
    filtered = Dict{Int64, Vector{Any}}()
    for (key, vectors) in data
        if length(vectors) > N
            filtered[key] = vectors
        end
    end
    return filtered
end

# """
#     initialize_on_manifold(F, res, id, idx_stable; factor=1.0, batch_size=100, emphasis=:neutral, power=1.0, num_relus=nothing)

# Initialize points on a manifold by starting from a base point in `res` and perturbing it along
# the eigenvectors given in `F`.

# # Arguments
# - `emphasis`: Can be :slow, :fast, or :neutral to control sampling distribution
#     - :slow emphasizes directions with smaller eigenvalues
#     - :fast emphasizes directions with larger eigenvalues
#     - :neutral uses uniform sampling (default behavior)
# - `power`: Controls the strength of the emphasis (default=1.0)
#     - Higher values increase the bias towards slow/fast directions
#     - Values between 0 and 1 decrease the bias
# """
# function initialize_on_manifold(F::Eigen, res::Vector, id::Int, idx_stable::Vector; 
#                               factor=1.0, 
#                               batch_size=100, 
#                               emphasis=:neutral,
#                               power=1.0,
#                               num_relus=nothing,
#                               n_points_needed=1000)
#     # Extract base point correctly from res structure
#     base_point = res[1][1][id][1]  # Convert to Vector explicitly
    
#     # Handle orthant mask differently for ALRNN vs regular RNN
#     if !isnothing(num_relus)
#         # ALRNN case: only last num_relus components participate in ReLU
#         orthant_mask = base_point[end-(num_relus-1):end] .> 0
#     else
#         # Regular RNN case: all components participate in ReLU
#         orthant_mask = base_point .> 0
#     end
    
#     z_start = Vector{typeof(base_point)}()
    
#     # Handle factor as either single value or vector
#     factors = isa(factor, Number) ? [factor] : factor
#     points_per_factor = ceil(Int, n_points_needed / length(factors))
    
#     # Pre-compute the eigenvector matrix for stable directions
#     E_stable = real(F.vectors[:, idx_stable])
#     λ_stable = real(F.values[idx_stable])
    
#     # Compute scaling factors based on emphasis with power adjustment
#     scales = if emphasis == :slow
#         1.0 ./ (abs.(λ_stable) .^ power)
#     elseif emphasis == :fast
#         abs.(λ_stable) .^ power
#     else
#         ones(length(λ_stable))
#     end
    
#     for current_factor in factors
#         points_collected = 0
        
#         while points_collected < points_per_factor
#             coefficients = ((rand(length(idx_stable), batch_size) .* 2 .- 1) .* 
#                           (current_factor .* scales)) #./ abs.(λ_stable)
            
#             perturbations = E_stable * coefficients
#             candidates = base_point .+ perturbations
            
#             if !isnothing(num_relus)
#                 valid_mask = vec(all(candidates[end-(num_relus-1):end, :][orthant_mask, :] .> 0, dims=1) .&
#                                all(candidates[end-(num_relus-1):end, :][.!orthant_mask, :] .<= 0, dims=1))
#             else
#                 valid_mask = vec(all(candidates[orthant_mask, :] .> 0, dims=1) .&
#                                all(candidates[.!orthant_mask, :] .<= 0, dims=1))
#             end
            
#             for idx in findall(valid_mask)
#                 if points_collected >= points_per_factor
#                     break
#                 end
#                 push!(z_start, Vector(view(candidates, :, idx)))  # Convert to Vector explicitly
#                 points_collected += 1
#             end
#         end
#     end
    
#     return z_start
# end


function get_region(points::Matrix{Float64}, num_relus::Int)
    activation_slice = @view points[end-num_relus+1:end, :]
    activations = activation_slice .> 0
    
    # Fix: Use proper broadcasting dimensions
    exponents = 2 .^ (0:num_relus-1)
    regions = sum(activations .* reshape(exponents, :, 1), dims=1)
    return vec(regions)
end

# function sample_from_basis(center::Vector, basis::Matrix, n_points::Int; 
#                          max_radius::Float64=0.1)
#     points = Vector{Vector{Float64}}()
#     dim = size(basis, 2)
    
#     while length(points) < n_points
#         # Sample on unit sphere in manifold dimension
#         coeffs = randn(dim)
#         coeffs = coeffs ./ norm(coeffs) * (rand() * max_radius)
#         new_point = center + basis * coeffs
#         push!(points, new_point)
#     end
#     return points
# end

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
        
        # Check which points stayed in the same region
        new_regions = get_region(next_points, num_relus)
        same_region_mask = (new_regions .== region) .& valid_points
        
        # Initialize flow vectors for all points as nothing
        point_flows = Vector{Union{Nothing, Vector{Float64}}}(nothing, n_region_points)
        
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


function perform_pca_on_regions1(region_data::Dict{Int, Dict{Symbol, Any}})
    region_bases = Dict{Int, Dict{Symbol, Any}}()

    for (region, data) in region_data
        # Get differences and ensure proper dimensions
        differences = data[:differences]
        d = size(data[:points], 1)  # Get original dimension from points
        
        # Handle empty differences case
        if size(differences, 2) == 0
            differences = Matrix{Float64}(undef, d, 0)
        end

        # Get valid flow vectors with proper dimensions
        flows = data[:flows]
        valid_flows = filter(!isnothing, flows)
        flow_matrix = if !isempty(valid_flows)
            hcat(valid_flows...)
        else
            Matrix{Float64}(undef, d, 0)  # Maintain d rows even when empty
        end

        # Skip if no data after dimension fixes
        if size(differences, 2) == 0 && size(flow_matrix, 2) == 0
            continue
        end

        # Now safe to combine
        combined_data = hcat(differences, flow_matrix)
        
        # Rest of PCA processing remains the same
        pca_input = collect(transpose(combined_data))
        _, basis_vecs, explained_var = find_pca_dimension_(pca_input; 
            variance_threshold=1.1,
            return_variance=true)
        basis_vecs = transpose(basis_vecs)

        region_bases[region] = Dict(
            :basis => basis_vecs,
            :explained_variance => explained_var,
            :n_differences => size(differences, 2),
            :n_flows => size(flow_matrix, 2)
        )
    end
    
    return region_bases
end
function find_pca_dimension_(
    X::Matrix{<:Real}; 
    variance_threshold::Float64 = 0.95,
    return_variance::Bool = false
)
    # Convert to Float64 and remove invalid rows/columns
    Xfloat = Matrix{Float64}(X)
    
    # Filter out rows with any NaN/Inf values
    valid_rows = mapslices(row -> all(isfinite.(row)), Xfloat, dims=2)[:]
    Xfloat = Xfloat[valid_rows, :]
    
    # Check if we have enough data after filtering
    if size(Xfloat, 1) < 2 || size(Xfloat, 2) < 1
        @warn "Insufficient valid data for PCA (shape $(size(Xfloat)))"
        return 0, zeros(size(X, 2), 0)
    end

    meanX = mean(Xfloat, dims=1)
    Xcentered = Xfloat .- meanX

    # Handle zero variance columns with better noise injection
    col_vars = var(Xcentered, dims=1)
    zero_var_cols = findall(col_vars .== 0)
    if !isempty(zero_var_cols)
        @warn "Zero variance in columns $zero_var_cols, adding scaled noise"
        for col in zero_var_cols
            # Add noise proportional to other columns' variances
            scale = maximum(col_vars) > 0 ? sqrt(maximum(col_vars)) : 1e-6
            Xcentered[:, col] .= randn(size(Xcentered, 1)) .* scale .* 1e-3
        end
    end

    # Perform SVD
    try
        U, S, Vt = svd(Xcentered)
        
        # Calculate variance explained
        total_variance = sum(S.^2)
        var_explained = S.^2 ./ total_variance
        
        # Find optimal dimension
        k_opt = findfirst(x -> x >= variance_threshold, cumsum(var_explained))
        k_opt = something(k_opt, length(S))
        
        if return_variance
            return k_opt, Vt', var_explained
        else
            return k_opt, Vt'
        end
        
    catch e
        @warn "SVD failed: $e"
        return 0, zeros(size(X, 2)), 0
    end
end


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
        println("current_factor: $current_factor")
        points_collected = 0
        while points_collected < points_per_factor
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

"""
TODO: this is not correct yet
"""
function find_manifold_boundaries(x0::Vector, V::Matrix, num_relus::Int)

    # Get dimensions
    total_dim = length(x0)
    manifold_dim = size(V, 2)
    
    # Project to first 3 dimensions
    x0_3 = x0[1:3]
    PV = V[1:3, :]
    
    # Container for candidate boundary points
    Y_candidates = Vector{Vector{Float64}}()
    
    # Check intersections with ReLU hyperplanes
    for j in (total_dim-num_relus+1):total_dim
        # Get the j-th row as a vector (1×N matrix)
        v_j = V[j:j, :]  # Keep as row vector for proper matrix operations
        
        # Skip if constraint is not active
        if norm(v_j) < 1e-12
            continue
        end
        
        # Compute minimum norm solution: α = -v_j' * x0[j] / (v_j * v_j')
        alpha = -x0[j] * v_j' / (v_j * v_j')
        
        # Compute candidate point in full space
        x_candidate = x0 .+ V * alpha
        
        # Check ReLU constraints
        valid = true
        for k in (total_dim-num_relus+1):total_dim
            k == j && continue  # Skip the current constraint
            if sign(x_candidate[k]) != sign(x0[k])
                valid = false
                break
            end
        end
        
        if valid
            # Project to 3D and store
            y_candidate = x0_3 .+ PV * alpha
            push!(Y_candidates, real.(y_candidate))
        end
    end
    
    # Calculate coordinate limits
    limits = Dict{Int,Tuple{Union{Float64,Nothing},Union{Float64,Nothing}}}()
    for k in 1:3
        vals = [y[k] for y in Y_candidates]
        pos_vals = filter(>(0), vals)
        neg_vals = filter(<(0), vals)
        limits[k] = (
            isempty(neg_vals) ? nothing : maximum(neg_vals),
            isempty(pos_vals) ? nothing : minimum(pos_vals)
        )
    end
    
    return Y_candidates, limits
end