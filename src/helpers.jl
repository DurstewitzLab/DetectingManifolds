"""
    generate_bitflip_k(bitvector, k)

Generate all versions of the Boolean `bitvector` where exactly `k` entries are flipped.
"""
function generate_bitflip_k(bitvector, k)
    M = length(bitvector)
    bitflip_k_versions = []
    mutable_bitvector = copy(bitvector)  # Create a mutable copy
    for indices in combinations(1:M, k)
        for i in indices
            mutable_bitvector[i] = !mutable_bitvector[i]
        end
        push!(bitflip_k_versions, copy(mutable_bitvector))
        for i in indices  # Reset the bits to original
            mutable_bitvector[i] = !mutable_bitvector[i]
        end
    end
    return bitflip_k_versions
end

"""
    euclidean_distance(p1, p2)

Compute the Euclidean distance between points `p1` and `p2`.
"""
function euclidean_distance(p1, p2)
    return sqrt(sum((p1 .- p2) .^ 2))
end

"""
    construct_alrnn_relu_matrix(number_quadrant, dim, num_relus)

Construct a diagonal matrix used in ALRNN.
(Note: This function assumes that `construct_relu_matrix` is available from SCYFI.)
"""
construct_alrnn_relu_matrix(number_quadrant::Union{Int128, BigInt}, dim::Integer, num_relus::Integer) = 
    Diagonal(vcat(ones(dim - num_relus), diag(construct_relu_matrix(number_quadrant, num_relus))))


    
"""
PLRNN step
"""
function latent_step_big_float(z:: Array, A:: Array, W:: Array, h::Array)
    return A*z + W*max.(0,z) + h
end

"""
ALRNN step
"""
function latent_step_big_float(z:: Array, A:: Array, W:: Array, h::Array,num_relus)
    return A*z + W* vcat(z[1:end-num_relus,:], max.(0,z)[end-(num_relus-1):end,:]) + h
end

"""
shPLRNN step
"""
function  latent_step_big_float(
    z::AbstractArray,
    A::AbstractVector,
    W₁::AbstractMatrix,
    W₂::AbstractMatrix,
    h₁::AbstractVector,
    h₂::AbstractVector,
    is_clipped::Bool=false)
    if is_clipped
        return A .* z .+ W₁ * (max.(W₂ * z .+ h₂,0) .- max.(W₂ * z, 0)) .+ h₁
    else
        return A .* z .+ W₁ * max.(W₂ * z .+ h₂,0) .+ h₁
    end
end

"""
Matrix describing the Relu function for different quadrants(subcompartments)
"""
function construct_relu_matrix(number_quadrant::Union{Int128, BigInt}, dim::Integer)
    quadrant_index = bitstring(number_quadrant)
    return Diagonal(convert(Array{Bool},collect(reverse(quadrant_index[length(quadrant_index)-dim+1:end])).=='1'))
end

# Helper functions for all backward step implementations
function try_activation_pattern(z::AbstractArray, z_candidate::AbstractArray, D::Diagonal, D_pool::Any)
    D_int = parse(Int128, join(diag(Bool.(D)) .|> (x -> x ? "1" : "0")), base=2)
    if D_int ∈ D_pool
        return z_candidate, D_pool, true
    else
        push!(D_pool, D_int)
        return z_candidate, D_pool, true
    end
end

function check_consistency(z::AbstractArray, z_forward::AbstractArray)
    return round.(Float64.(z), sigdigits=2) ≈ round.(Float64.(z_forward), sigdigits=2)
end

function analyze_manifold_dimension(eigenvectors, eigenvalues; threshold=0.95,projected_subspace=[1,2,3])
    # Project eigenvectors to 3D
    projected_vectors = eigenvectors[projected_subspace, :]
    
    # Method 1: Using singular values of projected vectors
    U, S, V = svd(projected_vectors)
    total_variance = sum(S.^2)
    explained_variance_ratio = cumsum(S.^2) ./ total_variance
    
    # Find dimension where we explain threshold% of variance
    dim_pca = findfirst(explained_variance_ratio .>= threshold)
    
    # Method 2: Count significant eigenvalues
    # This tells us the dimension in the original space
    dim_eigen = count(abs.(eigenvalues) .> 0.)
    
    println("Manifold Analysis:")
    println("Singular values of projection: ", round.(S, digits=6))
    println("Explained variance ratios: ", round.(explained_variance_ratio, digits=3))
    println("Estimated dimension (PCA): ", dim_pca)
    println("Original dimension (eigenvalues): ", dim_eigen)
    
    return dim_pca, S, explained_variance_ratio
end

# Helper functions for different dimensional visualizations
function plot_1d_manifold(eigenvectors, center_point; scale=0.1)
    # Use primary direction (first singular vector)
    U, S, V = svd(eigenvectors[1:3, :])
    primary_direction = U[:, 1]
    
    # Create line
    t = range(-scale, scale, length=100)
    points = [center_point[1:3] + t_i * primary_direction for t_i in t]
    
    # Plot
    plo = plot3d([p[1] for p in points], 
                 [p[2] for p in points], 
                 [p[3] for p in points],
                 linewidth=2,
                 color=:blue,
                 xlabel="z₁", ylabel="z₂", zlabel="z₃",
                 legend=false)
    
    # Add center point
    scatter!(plo, [center_point[1]], [center_point[2]], [center_point[3]],
            color=:red, markersize=4)
            
    return plo
end

function plot_2d_manifold(eigenvectors, center_point; grid_size=20, scale=0.1)
    # Use first two singular vectors
    U, S, V = svd(eigenvectors[1:3, :])
    basis = U[:, 1:2]
    
    # Create grid
    u = range(-scale, scale, length=grid_size)
    v = range(-scale, scale, length=grid_size)
    X = zeros(grid_size, grid_size)
    Y = zeros(grid_size, grid_size)
    Z = zeros(grid_size, grid_size)
    
    for (i, ui) in enumerate(u)
        for (j, vj) in enumerate(v)
            point = center_point[1:3] + ui * basis[:, 1] + vj * basis[:, 2]
            X[i,j] = point[1]
            Y[i,j] = point[2]
            Z[i,j] = point[3]
        end
    end
    
    plo = surface(X, Y, Z, alpha=0.6, color=:blue,
                 xlabel="z₁", ylabel="z₂", zlabel="z₃",
                 legend=false)
                 
    return plo
end