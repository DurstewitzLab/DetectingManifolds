# ---------------------------
# Manifold-Related Functions for shPLRNN
# ---------------------------

# This file contains only functions that have been modified for the shPLRNN model.
# For functions that are the same between ALRNN and shPLRNN models, please refer to manifolds_ALRNN.jl


"""
    initialize_on_manifold(F, res, id, idx_stable; factor=1.0, batch_size=100, emphasis=:neutral, power=1.0, num_relus=nothing, W2=nothing, h2=nothing)

Initialize points on a manifold by starting from a base point in `res` and perturbing it along
the eigenvectors given in `F`.

# Arguments
- `emphasis`: Can be :slow, :fast, or :neutral to control sampling distribution
    - :slow emphasizes directions with smaller eigenvalues
    - :fast emphasizes directions with larger eigenvalues
    - :neutral uses uniform sampling (default behavior)
- `power`: Controls the strength of the emphasis (default=1.0)
    - Higher values increase the bias towards slow/fast directions
    - Values between 0 and 1 decrease the bias
- `W2`, `h2`: Parameters for the shPLRNN to compute ReLU activations
"""
function initialize_on_manifold(F::Eigen, res::Vector, id::Int, idx_stable::Vector; 
                              factor=1.0, 
                              batch_size=100, 
                              emphasis=:neutral,
                              power=1.0,
                              num_relus=nothing,
                              n_points_needed=1000,
                              W2=nothing, 
                              h2=nothing)
    # Extract base point correctly from res structure
    base_point = res[1][1][id][1]  # Convert to Vector explicitly
    
    # Handle orthant mask differently for shPLRNN vs ALRNN
    if !isnothing(W2) && !isnothing(h2)
        # shPLRNN case: ReLU applied to W2*z + h2
        relu_input = W2 * base_point + h2
        orthant_mask = relu_input .> 0
    else
        # Fallback to ALRNN behavior
        if !isnothing(num_relus)
            # Only last num_relus components participate in ReLU
            orthant_mask = base_point[end-(num_relus-1):end] .> 0
        else
            # All components participate in ReLU
            orthant_mask = base_point .> 0
        end
    end
    
    z_start = Vector{typeof(base_point)}()
    
    # Handle factor as either single value or vector
    factors = isa(factor, Number) ? [factor] : factor
    points_per_factor = ceil(Int, n_points_needed / length(factors))
    
    # Pre-compute the eigenvector matrix for stable directions
    E_stable = real(F.vectors[:, idx_stable])
    λ_stable = real(F.values[idx_stable])
    
    # Compute scaling factors based on emphasis with power adjustment
    scales = if emphasis == :slow
        1.0 ./ (abs.(λ_stable) .^ power)
    elseif emphasis == :fast
        abs.(λ_stable) .^ power
    else
        ones(length(λ_stable))
    end
    
    for current_factor in factors
        points_collected = 0
        
        while points_collected < points_per_factor
            coefficients = ((rand(length(idx_stable), batch_size) .* 2 .- 1) .* 
                          (current_factor .* scales)) #./ abs.(λ_stable)
            
            perturbations = E_stable * coefficients
            candidates = base_point .+ perturbations
            
            # Check ReLU constraints for shPLRNN model
            if !isnothing(W2) && !isnothing(h2)
                # Compute ReLU inputs for all candidates
                relu_inputs = W2 * candidates .+ h2
                # Check which candidates maintain the same activation pattern
                valid_mask = vec(all(relu_inputs[orthant_mask, :] .> 0, dims=1) .&
                               all(relu_inputs[.!orthant_mask, :] .<= 0, dims=1))
            else
                # Fallback to original ALRNN behavior
                if !isnothing(num_relus)
                    valid_mask = vec(all(candidates[end-(num_relus-1):end, :][orthant_mask, :] .> 0, dims=1) .&
                                   all(candidates[end-(num_relus-1):end, :][.!orthant_mask, :] .<= 0, dims=1))
                else
                    valid_mask = vec(all(candidates[orthant_mask, :] .> 0, dims=1) .&
                                   all(candidates[.!orthant_mask, :] .<= 0, dims=1))
                end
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
    
    return z_start
end

"""
    get_region(points, num_relus; W2=nothing, h2=nothing)

Determine the region (orthant) of each point based on ReLU activation patterns.
For shPLRNN, regions are determined by W2*z+h2 > 0 patterns.
"""
function get_region(points::Matrix{Float64}, num_relus::Int; W2=nothing, h2=nothing)
    # For shPLRNN model, compute region based on W2*z+h2
    if !isnothing(W2) && !isnothing(h2)
        # Calculate ReLU inputs for each point
        relu_inputs = W2 * points .+ h2
        activations = relu_inputs .> 0
    else
        # Fallback to original ALRNN behavior
        activation_slice = @view points[end-num_relus+1:end, :]
        activations = activation_slice .> 0
    end
    
    # Fix: Use proper broadcasting dimensions
    exponents = 2 .^ (0:size(activations, 1)-1)
    regions = sum(activations .* reshape(exponents, :, 1), dims=1)
    return vec(regions)
end

function sample_from_basis(center::Vector, basis::Matrix, n_points::Int; 
                         max_radius::Float64=0.1)
    points = Vector{Vector{Float64}}()
    dim = size(basis, 2)
    
    while length(points) < n_points
        # Sample on unit sphere in manifold dimension
        coeffs = randn(dim)
        coeffs = coeffs ./ norm(coeffs) * (rand() * max_radius)
        new_point = center + basis * coeffs
        push!(points, new_point)
    end
    return points
end

"""
    propagate_points_until_new_region(A, W1, W2, h1, h2, initial_points; is_stable=true, max_steps=100, min_points=30)

Propagate points forward/backward in time until they cross to a new region (orthant).
Modified for shPLRNN model.
"""
function propagate_points_until_new_region(A::Matrix, W1::Matrix, W2::Matrix, h1::Vector, h2::Vector, 
    initial_points::Vector{Vector{Float64}};
    is_stable::Bool=true,
    max_steps::Int=100,
    min_points::Int=30)
    
    # Convert input to matrix format at start
    current_points = hcat(initial_points...)
    
    # Initialize tracking structures
    n_points = size(current_points, 2)
    active_mask = trues(n_points)
    
    # Get number of ReLUs from W2 rows
    num_relus = size(W2, 1)
    
    # Precompute initial regions
    if is_stable
        points_and_valid, valid_initial = latent_step_backwards_batch(current_points, A, W1, W2, h1, h2)
        initial_regions = get_region(points_and_valid, num_relus; W2=W2, h2=h2)
        # Update active mask based on initial validity
        active_mask = active_mask .& valid_initial
    else
        initial_regions = get_region(current_points, num_relus; W2=W2, h2=h2)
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
            points_and_valid, valid_points = latent_step_backwards_batch(batch_matrix, A, W1, W2, h1, h2)
        else
            points_and_valid, valid_points = latent_step_big_float(batch_matrix, A, W1, W2, h1, h2)
        end
        
        # Update active mask to remove invalid points
        active_mask[active_indices[.!valid_points]] .= false
        
        # Continue only with valid points
        valid_active_indices = active_indices[valid_points]
        if isempty(valid_active_indices)
            continue
        end
        
        # Get regions for new points
        new_regions = get_region(points_and_valid, num_relus; W2=W2, h2=h2)
        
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

"""
    identify_regions_and_capture_flow(A, W1, W2, h1, h2, current_points; is_stable=true, min_points=30)

For all points, identify the region they're in and capture the flow direction by taking one step.
Modified for shPLRNN model.
"""
function identify_regions_and_capture_flow(A::Matrix, W1::Matrix, W2::Matrix, h1::Vector, h2::Vector,
    current_points::Matrix{Float64}; 
    is_stable::Bool=true,
    min_points::Int=30)
    
    # Get number of ReLUs from W2 rows
    num_relus = size(W2, 1)
    
    # Get initial regions for all points
    initial_regions = get_region(current_points, num_relus; W2=W2, h2=h2)
    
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
            next_points, valid_points = latent_step_backwards_batch(region_points, A, W1, W2, h1, h2)
        else
            next_points, valid_points = latent_step_big_float(region_points, A, W1, W2, h1, h2)
        end
        
        # Check which points stayed in the same region
        new_regions = get_region(next_points, num_relus; W2=W2, h2=h2)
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



"""
    initialize_on_manifold_basis(eigenvectors, base_point, idx_stable, λ_stable; ...)

Initialize points on a manifold basis for shPLRNN model.
"""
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
    power=1.0,
    W2=nothing,
    h2=nothing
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
        
        # Check if R matrix is singular before inverting
        R_cond = cond(R)
        if R_cond > 1e14
            @warn "R matrix from QR decomposition is near-singular (condition number: $R_cond). Using regularization."
            # Apply regularization to make the matrix invertible
            ε = 1e-10
            R_reg = R + ε * I
            transformed_operator = R_reg * Diagonal(λ_stable) * pinv(R_reg)
        else
            # Safe to invert
            try
                transformed_operator = R * Diagonal(λ_stable) * inv(R)
            catch e
                @warn "Failed to invert R matrix: $e. Using pseudoinverse instead."
                transformed_operator = R * Diagonal(λ_stable) * pinv(R)
            end
        end
        
        # The diagonal elements give us the effective eigenvalues in the new basis
        effective_λ = real.(diag(transformed_operator))
    else
        basis = copy(E_stable)
        effective_λ = copy(λ_stable)
        for i in 1:size(basis, 2)
            basis[:, i] = basis[:, i] / norm(basis[:, i])
        end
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
    
    # Determine orthant mask based on model type (shPLRNN vs ALRNN)
    if !isnothing(W2) && !isnothing(h2)
        # shPLRNN case: check ReLU applied to W2*z + h2
        relu_input = W2 * base_point + h2
        orthant_mask = relu_input .> 0
    else
        # ALRNN case
        orthant_mask = isnothing(num_relus) ? base_point .> 0 : 
            base_point[end-(num_relus-1):end] .> 0
    end
    
    z_start = Vector{Vector{Float64}}()
    for current_factor in factors
        println("current_factor: $current_factor")
        points_collected = 0
        while points_collected < points_per_factor
            coefficients = randn(length(idx_stable), batch_size) .* current_factor
            coefficients .*= scales
            
            perturbations = basis * coefficients
            candidates = base_point .+ perturbations
            
            # Check orthant constraints based on model type
            if !isnothing(W2) && !isnothing(h2)
                # shPLRNN: compute W2*z + h2 for each candidate
                relu_inputs = W2 * candidates .+ h2
                # Check which candidates maintain the same activation pattern
                valid_mask = vec(all(relu_inputs[orthant_mask, :] .> 0, dims=1) .&
                               all(relu_inputs[.!orthant_mask, :] .<= 0, dims=1))
            else
                # ALRNN: check constraints directly on z
                if !isnothing(num_relus)
                    valid_mask = vec(all(candidates[end-(num_relus-1):end, :][orthant_mask, :] .> 0, dims=1) .&
                                all(candidates[end-(num_relus-1):end, :][.!orthant_mask, :] .<= 0, dims=1))
                else
                    valid_mask = vec(all(candidates[orthant_mask, :] .> 0, dims=1) .&
                                all(candidates[.!orthant_mask, :] .<= 0, dims=1))
                end
            end
            
            for idx in findall(valid_mask)
                if points_collected >= points_per_factor
                    break
                end
                push!(z_start, Vector(view(candidates, :, idx)))
                points_collected += 1
            end
        end
    end

    return z_start, basis
end

# """
#     find_manifold_boundaries(x0, V, num_relus; W2=nothing, h2=nothing)

# Find the boundaries of the manifold in the shPLRNN model where ReLU activation patterns change.
# """
# function find_manifold_boundaries(x0::Vector, V::Matrix, num_relus::Int; W2=nothing, h2=nothing)
#     # Get dimensions
#     total_dim = length(x0)
#     manifold_dim = size(V, 2)
    
#     # Project to first 3 dimensions
#     x0_3 = x0[1:3]
#     PV = V[1:3, :]
    
#     # Container for candidate boundary points
#     Y_candidates = Vector{Vector{Float64}}()
    
#     # Compute relevant ReLU constraints
#     if !isnothing(W2) && !isnothing(h2)
#         # shPLRNN case: check boundaries for W2*z + h2 = 0
#         constraints = W2 * V  # How the basis vectors affect ReLU inputs
#         constraint_values = W2 * x0 + h2  # Current ReLU input values
#     else
#         # ALRNN case: check boundaries for specific elements of z = 0
#         constraints = V[total_dim-num_relus+1:total_dim, :]
#         constraint_values = x0[total_dim-num_relus+1:total_dim]
#     end
    
#     # For each constraint, find where it crosses zero
#     for j in 1:size(constraints, 1)
#         v_j = constraints[j:j, :]  # Keep as row vector
        
#         # Skip if constraint is not active
#         if norm(v_j) < 1e-12
#             continue
#         end
        
#         # Compute minimum norm solution to reach boundary
#         alpha = -constraint_values[j] * v_j' / (v_j * v_j')
        
#         # Compute candidate point in full space
#         x_candidate = x0 .+ V * alpha
        
#         # Check if other constraints remain satisfied
#         valid = true
#         if !isnothing(W2) && !isnothing(h2)
#             # For shPLRNN: check all ReLU inputs
#             relu_inputs = W2 * x_candidate + h2
#             relu_inputs_at_x0 = W2 * x0 + h2
#             for k in 1:length(relu_inputs)
#                 k == j && continue  # Skip the current constraint
#                 if sign(relu_inputs[k]) != sign(relu_inputs_at_x0[k])
#                     valid = false
#                     break
#                 end
#             end
#         else
#             # For ALRNN: check direct coordinates
#             for k in (total_dim-num_relus+1):total_dim
#                 k == (total_dim-num_relus+j) && continue  # Skip current constraint
#                 if sign(x_candidate[k]) != sign(x0[k])
#                     valid = false
#                     break
#                 end
#             end
#         end
        
#         if valid
#             # Project to 3D and store
#             y_candidate = x0_3 .+ PV * alpha
#             push!(Y_candidates, real.(y_candidate))
#         end
#     end
    
#     # Calculate coordinate limits
#     limits = Dict{Int,Tuple{Union{Float64,Nothing},Union{Float64,Nothing}}}()
#     for k in 1:3
#         vals = [y[k] for y in Y_candidates]
#         pos_vals = filter(>(0), vals)
#         neg_vals = filter(<(0), vals)
#         limits[k] = (
#             isempty(neg_vals) ? nothing : maximum(neg_vals),
#             isempty(pos_vals) ? nothing : minimum(pos_vals)
#         )
#     end
    
#     return Y_candidates, limits
# end