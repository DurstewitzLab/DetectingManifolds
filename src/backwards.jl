# -------------------------------
# Backwards Time Series Functions
# -------------------------------

# === ALRNN Backwards Functions ===
using Base.Threads
"""
    get_latent_time_series_backwards(time_steps, A, W, h, dz, num_relus; z_0=nothing, D_pool=[], traj=nothing, correction_T=nothing)

Backward integration for an ALRNN model.
"""
function get_latent_time_series_backwards(time_steps::Integer, A::Array, W::Array, h::Array, dz::Integer, num_relus::Integer;
    z_0::Array = nothing, D_pool::Any = [], traj=nothing, correction_T=nothing)
    if z_0 === nothing
        z = transpose(randn(1, dz))
    else
        z = z_0
    end
    trajectory = Array{Array}(undef, time_steps)
    trajectory[1] = z_0
    for t = 2:time_steps
        z, D_pool = latent_step_backwards(z, A, W, h, num_relus, D_pool)
        # Return early if the step fails or diverges
        if z === nothing
            return trajectory[1:t-1],D_pool
        end
        #return if value out of interesting regime
        if any(abs.(z) .> 100000)
            return trajectory[1:t-1],D_pool
        end
        trajectory[t] = z
    end
    return trajectory,D_pool
end

function latent_step_backwards(z::Array, A::Array, W::Array, h::Array, num_relus::Integer, D_pool::Any)
    dims = size(A, 1)
    fixed_ones = ones(dims - num_relus)
    
    # Try initial activation pattern
    function try_pattern(activation_pattern)
        D = Diagonal(vcat(fixed_ones, activation_pattern))
        try
            z_candidate = BigFloat.(Arblib.inv(A + W * D) * (z - h))
            z_forward = latent_step_big_float(z_candidate, A, W, h, num_relus)
            
            if check_consistency(z, z_forward)
                return try_activation_pattern(z, z_candidate, D, D_pool)
            end
        catch ex
            isa(ex, SingularException) && return nothing, D_pool, false
            rethrow(ex)
        end
        return nothing, D_pool, false
    end
    
    # 1. Try current pattern
    result = try_pattern(z[end - (num_relus - 1):end] .> 0)
    !isnothing(result[1]) && return result[1:2]
    
    # 2. Try pattern from D_pool
    for D_int in D_pool
        D_pattern = convert(Array{Bool}, collect(bitstring(D_int)[end - dims + 1:end]) .== "1")
        result = try_pattern(D_pattern[end - (num_relus - 1):end])
        !isnothing(result[1]) && return result[1:2]
    end
    
    # 3. Try systematic bitflips
    initial_pattern = z[end - (num_relus - 1):end] .> 0
    for k = 1:num_relus
        D_versions = generate_bitflip_k(initial_pattern, k)
        for pattern in D_versions
            result = try_pattern(pattern)
            !isnothing(result[1]) && return result[1:2]
        end
    end
    
    return nothing, D_pool
end

# === shPLRNN Backwards Functions ===

"""
    get_latent_time_series_backwards(time_steps, A, W₁, W₂, h₁, h₂, dz; z_0=nothing)

Backward integration for a shPLRNN model.
"""
function get_latent_time_series_backwards(time_steps::Integer,
    A::AbstractMatrix,
    W₁::AbstractMatrix,
    W₂::AbstractMatrix,
    h₁::AbstractVector,
    h₂::AbstractVector,
    dz::Integer; 
    D_pool::Any = [],
    z_0::Array = nothing)
    
    if z_0 === nothing
        z = transpose(randn(1, dz))
    else
        z = z_0
    end
    trajectory = Array{Array}(undef, time_steps)
    trajectory[1] = z_0
    for t = 2:time_steps
        z, D_pool = latent_step_backwards(z, A, W₁, W₂, h₁, h₂, D_pool)
        # Return early if the step fails or diverges
        if z === nothing || any(abs.(z) .> 100000)
            return trajectory[1:t-1], D_pool
        end
        trajectory[t] = z
    end
    return trajectory, D_pool
end

"""
latent step backwards for the shallow PLRNN shPLRNN
"""
function latent_step_backwards(z::AbstractArray, A::AbstractMatrix, W₁::AbstractMatrix, 
                             W₂::AbstractMatrix, h₁::AbstractVector, h₂::AbstractVector, D_pool::Any)
    function try_pattern(activation_pattern)
        D = Diagonal(activation_pattern)
        try
            z_candidate = BigFloat.(Arblib.inv(A + W₁ * D * W₂) * (z - W₁ * D * h₂ - h₁))
            z_forward = latent_step(z_candidate, diag(A), W₁, W₂, h₁, h₂)
            
            if check_consistency(z, z_forward)
                return try_activation_pattern(z, z_candidate, D, D_pool)
            end
        catch ex
            isa(ex, SingularException) && return nothing, D_pool, false
            rethrow(ex)
        end
        return nothing, D_pool, false
    end
    
    # 1. Try initial pattern
    initial_pattern = (W₂ * z + h₂) .> 0
    result = try_pattern(initial_pattern)
    !isnothing(result[1]) && return result[1:2]
    
    # 2. Try patterns from D_pool
    dims = length(initial_pattern)
    for D_int in D_pool
        D_pattern = convert(Array{Bool}, collect(bitstring(D_int)[end - dims + 1:end]) .== "1")
        result = try_pattern(D_pattern)
        !isnothing(result[1]) && return result[1:2]
    end
    
    # 3. Try systematic bitflips
    for k = 1:dims
        D_versions = generate_bitflip_k(initial_pattern, k)
        for pattern in D_versions
            result = try_pattern(pattern)
            !isnothing(result[1]) && return result[1:2]
        end
    end
    
    return nothing, D_pool
end

"""
    latent_step_backwards_batch(Z, A, W₁, W₂, h₁, h₂)

Compute backwards latent steps for multiple points in parallel for shPLRNN model.
Takes a matrix Z where each column is a state vector, and returns:
1. A matrix of the next states (for valid points)
2. A boolean vector indicating which points were valid

This batch version uses multithreading for parallel computation.
"""
function latent_step_backwards_batch(Z::Matrix{<:Real}, A::Matrix, W₁::Matrix, W₂::Matrix, h₁::Vector, h₂::Vector)
    n_dims, n_points = size(Z)
    Z_next = similar(Z)
    D_pool = Set{Int128}()
    valid_points = trues(n_points)  # Track which points are valid
    
    # Process each point in parallel
    @threads for i in 1:n_points
        z = convert(Vector{Float64}, Z[:, i])
        z_back, _ = latent_step_backwards(z, A, W₁, W₂, h₁, h₂, D_pool)
        if z_back === nothing
            valid_points[i] = false  # Mark point as invalid
            continue
        end
        Z_next[:, i] = z_back
    end
    
    # Return only valid points
    return Z_next[:, valid_points], valid_points
end

"""
    latent_step_big_float(z, A, W₁, W₂, h₁, h₂)

Forward latent step for shPLRNN with high precision BigFloat computation.
"""
function latent_step_big_float(Z::Matrix{<:Real}, A::Matrix, W₁::Matrix, W₂::Matrix, h₁::Vector, h₂::Vector)
    n_dims, n_points = size(Z)
    Z_next = similar(Z)
    valid_points = trues(n_points)
    
    @threads for i in 1:n_points
        z = convert(Vector{Float64}, Z[:, i])
        # Regular forward step for shPLRNN: z' = A*z + W₁*ReLU(W₂*z + h₂) + h₁
        relu_input = W₂ * z + h₂
        relu_output = max.(relu_input, 0)
        z_next = A * z + W₁ * relu_output + h₁
        
        # Check for validity (no NaN/Inf)
        if any(isnan, z_next) || any(isinf, z_next)
            valid_points[i] = false
            continue
        end
        
        Z_next[:, i] = z_next
    end
    
    return Z_next[:, valid_points], valid_points
end

# === PLRNN Backwards Functions ===

"""
    get_latent_time_series_backwards(time_steps, A, W, h, dz; z_0=nothing, traj=nothing, correction_T=nothing)

Backward integration for a PLRNN model.
"""
function get_latent_time_series_backwards(time_steps::Integer, A::Array, W::Array, h::Array, dz::Integer;
    D_pool::Any = [],
    z_0::Array = nothing)

    if z_0 === nothing
        z = transpose(randn(1, dz))
    else
        z = z_0
    end
    trajectory = Array{Array}(undef, time_steps)
    trajectory[1] = z_0
    for t = 2:time_steps
        z, D_pool = latent_step_backwards(z, A, W, h, D_pool)
        # Return early if the step fails or diverges
        if z === nothing || any(abs.(z) .> 100000)
            return trajectory[1:t-1], D_pool
        end
        trajectory[t] = z
    end
    return trajectory, D_pool
end
    
function latent_step_backwards(z::AbstractArray, A::AbstractMatrix, W::AbstractMatrix, 
                             h::AbstractVector, D_pool::Any,max_iterations::Int=100)
    function try_pattern(activation_pattern)
        D = Diagonal(activation_pattern)
        try
            z_candidate = BigFloat.(Arblib.inv(A + W * D) * (z - h))
            z_forward = latent_step(z_candidate, A, W, h)
            
            if check_consistency(z, z_forward)
                return try_activation_pattern(z, z_candidate, D, D_pool)
            end
        catch ex
            isa(ex, SingularException) && return nothing, D_pool, false
            rethrow(ex)
        end
        return nothing, D_pool, false
    end
    
    # 1. Try initial pattern
    result = try_pattern(z .> 0)
    !isnothing(result[1]) && return result[1:2]
    
    # 2. Try patterns from D_pool
    dims = length(z)
    for D_int in D_pool
        D_pattern = convert(Array{Bool}, collect(bitstring(D_int)[end - dims + 1:end]) .== "1")
        result = try_pattern(D_pattern)
        !isnothing(result[1]) && return result[1:2]
    end
    
    # 3. Try systematic bitflips
    
    for k = 1:dims
        D_versions = generate_bitflip_k(z .> 0, k)
        for pattern in D_versions
            result = try_pattern(pattern)
            !isnothing(result[1]) && return result[1:2]
            max_iterations -= 1
            if max_iterations == 0
                return nothing, D_pool
            end
        end
    end
    
    return nothing, D_pool
end

function latent_step_backwards_batch(Z::Matrix{<:Real}, A::Matrix, W::Matrix, h::Vector, num_relus::Int)
    n_dims, n_points = size(Z)
    Z_next = similar(Z)
    D_pool = Set{Int128}()
    valid_points = trues(n_points)  # Track which points are valid
    
    # Convert columns to regular arrays
    @threads for i in 1:n_points
        z = convert(Vector{Float64}, Z[:, i])
        z_back, _ = latent_step_backwards(z, A, W, h, num_relus, D_pool)
        if z_back === nothing
            valid_points[i] = false  # Mark point as invalid
            continue
        end
        Z_next[:, i] = z_back
    end
    
    # Return only valid points
    return Z_next[:, valid_points], valid_points
end

# """
#     latent_step_backwards(z, A, W₁, W₂, h₁, h₂)

# One backward step for a shPLRNN model.
# """
# function latent_step_backwards(z::AbstractArray,
#     A::AbstractMatrix,
#     W₁::AbstractMatrix,
#     W₂::AbstractMatrix,
#     h₁::AbstractVector,
#     h₂::AbstractVector)

#     D = Diagonal((W₂ * z + h₂) .> 0)
#     z_candidate = BigFloat.(Arblib.inv(A + W₁ * D * W₂) * (z - W₁ * D * h₂ - h₁))
#     z_forward = latent_step(z_candidate, diag(A), W₁, W₂, h₁, h₂)

#     if round.(z, sigdigits=5) == round.(z_forward, sigdigits=5)
#         return z_candidate
#     else
#         D = Diagonal((W₂ * z_candidate + h₂) .> 0)
#         z_candidate = BigFloat.(Arblib.inv(A + W₁ * D * W₂) * (z - W₁ * D * h₂ - h₁))
#         z_forward = latent_step(z_candidate, diag(A), W₁, W₂, h₁, h₂)
#         if round.(z, sigdigits=2) == round.(z_forward, sigdigits=2)
#             return z_candidate	
#         else
#             println(round.(z, digits=3))
#             println(z_candidate)
#             println(round.(z_forward, digits=3))
#             return error("HEURISTIC FAILED YOU NEED TO FIND A DIFFERENT SOLUTION")
#         end
#     end
# end
"""
#     latent_step_backwards(z, A, W, h)

# One backward step for a PLRNN model.
# """
# function latent_step_backwards(z::Array, A::Array, W::Array, h::Array)
#     D = Diagonal(z .> 0)
#     z_candidate = BigFloat.(Arblib.inv(A + W * D) * (z - h))
#     z_forward = latent_step(z_candidate, A, W, h)
#     if round.(z, sigdigits=5) == round.(z_forward, sigdigits=5)
#         return z_candidate
#     else
#         D = Diagonal(z_candidate .> 0)
#         z_candidate = BigFloat.(Arblib.inv(A + W * D) * (z - h))
#         z_forward = latent_step(z_candidate, A, W, h)
#         if round.(z, sigdigits=5) == round.(z_forward, sigdigits=5)
#             return z_candidate	
#         else
#             println(round.(z, digits=3))
#             println(z_candidate)
#             println(round.(z_forward, digits=3))
#             return error("HEURISTIC FAILED YOU NEED TO FIND A DIFFERENT SOLUTION")
#         end
#     end
# end