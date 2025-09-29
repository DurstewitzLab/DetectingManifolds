using SCYFI
using LinearAlgebra
using Plots
using Arblib 
using JSON
using Combinatorics
setprecision(256)
# Take the result from main.jl, find the unstable eigendirections and perturbe the system out of the saddle into that direction by a tiny amount
# propagate by drawing the trajectory 
#plotlyjs()
gr()

using Unitful, Latexify

default(grid=true, ; # Plots defaults

    fontfamily="Computer modern",

    label="" # only explicit legend entries

    )

set_default(; # Latexify defaults

    #unitformat=:slash # in case you want `m/s'

    )

"""
Plot analytical equations just as in the paper
"""
#define maps first
function step(z, A_L, A_R, h)
    if z[1] <= 0
       return A_L * z + h
    else
        return A_R * z + h
    end
end

function forward_map(x0, y0, A_L, A_R, h, T)
    x_series = Float64[]
    y_series = Float64[]
    x_k = x0
    y_k = y0
    for t = 1:T
        push!(x_series, x_k)
        push!(y_series, y_k)
        next_vals = step([x_k; y_k], A_L, A_R, h)
        x_k = next_vals[1]
        y_k = next_vals[2]
    end
    return x_series, y_series
end
# Define the adjugate function
function adjugate(A)
    return [A[2, 2] -A[1, 2]; -A[2, 1] A[1, 1]]
end
# Define the function for calculating Φ 
function compute_Phi(x_kp1, y_kp1, h1, h2, d, c, det_L)
    return (d / det_L) * (x_kp1 - h1) - (c / det_L) * (y_kp1 - h2)
end
function step_inv(z, A_L, A_R, h, det_L, det_R, d, c)
    h1, h2 = h
    Φ = compute_Phi(z[1], z[2], h1, h2, d, c, det_L)
    if Φ <= 0
        adj_A_L = adjugate(A_L)
        return (1/det_L) * (adj_A_L * z + [-A_L[2,2]*h[1] + A_L[1,2]*h[2]; A_L[2,1]*h[1] - A_L[1,1]*h[2]])
    else
        adj_A_R = adjugate(A_R)
       return (1/det_R) * (adj_A_R * z + [-A_R[2,2]*h[1] + A_R[1,2]*h[2]; A_R[2,1]*h[1] - A_R[1,1]*h[2]])
    end

end

# Function to generate a time series (inverse mapping)
function backward_map(xk1, yk1, A_L, A_R, h, det_L, det_R, T,d,c)
    x_series = Float64[]
    y_series = Float64[]
    x_kp1 = xk1
    y_kp1 = yk1
    for t in 1:T
        push!(x_series, x_kp1)
        push!(y_series, y_kp1)
        prev_vals = step_inv([x_kp1; y_kp1], A_L, A_R, h, det_L, det_R,d,c)
        x_kp1 = prev_vals[1]
        y_kp1 = prev_vals[2]
    end
    return x_series, y_series
end


function generate_bitflip_k(bitvector, k)
    M = length(bitvector)
    bitflip_k_versions = []
    mutable_bitvector = copy(bitvector)  # Create a mutable copy
    for indices in combinations(1:M, k)
        for i in indices
            mutable_bitvector[i] = !mutable_bitvector[i]
        end
        push!(bitflip_k_versions, copy(mutable_bitvector))  # Push a copy of the modified bitvector
        for i in indices  # Reset the modified bits back to original values
            mutable_bitvector[i] = !mutable_bitvector[i]
        end
    end
    return bitflip_k_versions
end


"""
ALRNN
"""
function get_latent_time_series_backwards(time_steps:: Integer, A:: Array, W:: Array, h:: Array, dz::Integer, num_relus::Integer; z_0:: Array= nothing,  D_pool::Any = [], traj=nothing, correction_T=nothing)
    if z_0 === nothing
        z = transpose(randn(1,dz))
    else
        z = z_0
    end
    trajectory = Array{Array}(undef, time_steps)
    trajectory[1] = z_0
    for t = 2:time_steps
        z,D_pool = latent_step_backwards(z, A, W, h, num_relus, D_pool)
        if z === nothing
            return trajectory[1:t-1],D_pool
        end
        #return if value out of interesting regime
        if any(abs.(z) .> 20000)
            return trajectory[1:t-1],D_pool
        end
        trajectory[t] = z
    end
    return trajectory,D_pool
end

"""
ALRNN step
"""
function latent_step_backwards(z:: Array, A:: Array, W:: Array, h::Array,num_relus::Integer, D_pool::Any)
    dims = size(A)[1]
    D = Diagonal(vcat(ones(dims-num_relus),z[end-(num_relus-1):end].>0))
    z_candidate =BigFloat.(Arblib.inv(A+W*D)*(z-h))
    z_forward=latent_step(z_candidate, A, W, h,num_relus)
    if round.(Float64.(z),sigdigits=2) ≈ round.(Float64.(z_forward),sigdigits=2)
        D_int= parse(Int, join(diag(Bool.(D)) .|> (x -> x ? "1" : "0")), base=2)
        if D_int ∈ D_pool
            return z_candidate,D_pool
        else
            push!(D_pool,D_int)
            return z_candidate,D_pool
        end
    else
        D = Diagonal(vcat(ones(dims-num_relus),z_candidate[end-(num_relus-1):end].>0))
        z_candidate =BigFloat.(Arblib.inv(A+W*D)*(z-h))
        z_forward=latent_step(z_candidate, A, W, h,num_relus)
        if round.(Float64.(z),sigdigits=2) ≈ round.(Float64.(z_forward),sigdigits=2)
            D_int= parse(Int, join(diag(Bool.(D)) .|> (x -> x ? "1" : "0")), base=2)
            if D_int ∈ D_pool
                return z_candidate,D_pool
            else
                push!(D_pool,D_int)
                return z_candidate,D_pool
            end	
        else
            #println("Test previously visited regions")
            for D_int in D_pool
                D = Diagonal(convert(Array{Bool},collect(bitstring(D_int)[length(bitstring(D_int))-dims+1:end]).=='1'))
                z_candidate =BigFloat.(Arblib.inv(A+W*D)*(z-h))
                z_forward=latent_step(z_candidate, A, W, h,num_relus)
                if round.(Float64.(z),sigdigits=2) ≈ round.(Float64.(z_forward),sigdigits=2)
                    return z_candidate,D_pool
                end
            end
            #println("entered combinatorics mode")
            D = Bool.(Diagonal(vcat(ones(dims-num_relus),z[end-(num_relus-1):end].>0)))
            for k=1:num_relus
               # println("Testing all flips of order $k")
                D_versions=generate_bitflip_k(diag(D)[end-(num_relus-1):end], k)
                for Ds in D_versions#0:0.1:50
                    D_=Diagonal(vcat(ones(dims-num_relus),Ds))
                    try
                        z_candidate =BigFloat.(Arblib.inv(A+W*D_)*(z-h))
                        z_forward=latent_step(z_candidate, A, W, h,num_relus)
                    catch ex 
                        if isa(ex,SingularException)
                            continue
                        else 
                            return error(ex)
                        end
                    end

                    if round.(Float64.(z),sigdigits=2) ≈ round.(Float64.(z_forward),sigdigits=2)
                        D_int= parse(Int, join(Bool.(diag(D_)) .|> (x -> x ? "1" : "0")), base=2)
                        if D_int ∈ D_pool
                            return z_candidate,D_pool
                        else
                            push!(D_pool,D_int)
                            return z_candidate,D_pool
                        end                        
                    end
                end
            end
            println(z)
            println(round.(Float64.(z),sigdigits=2))
            #println(z_candidate)
            println(round.(Float64.(z_forward),sigdigits=2))
            return nothing #error("HEURISTIC FAILED YOU NEED TO FIND A DIFFERENT SOLUTION")
        end
   
    end
end

function get_eig(A:: Array, W:: Array, D_list:: Array, order::Integer)
    e = I
    for i = 1:order
        e = (A + W * D_list[i]) * e
    end
    return eigen(e) 
end





function complex_to_dict(z::Complex)

    return Dict("real" => real(z),
"imag" => imag(z))

end




# Function to process arrays recursively

function process_array(arr)

    return map(arr) do x

        if x isa Array

            process_array(x)

        elseif x isa Complex

            complex_to_dict(x)

        else

            x

        end

    end

end


function extend_and_plot_line!(plo, start_point, direction; max_val=100.0,color="indianred", linewidth=20, alpha=0.1, leftright=[1,1])
    #for 2 linear subregions divided by x=0
    x1, y1 = start_point
    direction = sign(direction[1]) .*direction
    dx, dy = direction
    n =abs(max_val-x1)/dx*leftright[1]
    n_ =abs(x1)/(dx)*leftright[2]
    dx, dy = sign(x1)*direction
    
    
    # Plot the line
    plot!(plo,[x1 - n_*dx,x1 + n*dx],[y1 - n_*dy, y1 +n*dy],color=color,linewidth=linewidth,alpha=alpha)
    #plot!(plo,[x1,],[y1,],color=color,linewidth=linewidth,alpha=alpha)
    
    return plo
end



function spiral_trajectory_with_shift(
    λ::Complex, 
    v::Vector{ComplexF64},
    x1::Vector{Float64},   # point at n=0
    #x2::Vector{Float64},   # point at n=1
    x_star::Vector{Float64},
    N::Int,                # number of forward steps (0..N-1)
    M::Int                 # number of backward steps ( -1.. -M )
) :: Matrix{Float64}

    # -- 1. Shift x1, x2 by x_star => p1, p2
    p1 = x1 .- x_star
    #p2 = x2 .- x_star

    # -- 2. Decompose λ = r e^{iθ}
    r = abs(λ)
    θ = angle(λ)

    # -- 3. Decompose v = a + i b
    a = real(v)
    b = imag(v)
    d = length(a)

    # -- 4. Solve p1 = α1 a + β1 b
    M_mat = hcat(a, b)       # d×2
    α1, β1 = M_mat \ p1      # least-squares => exact if p1 in span(a,b)

    # p1 = ρ [cos(φ)*a - sin(φ)*b] => α1 = ρ cos(φ), β1 = -ρ sin(φ)
    ρ = sqrt(α1^2 + β1^2)
    φ = atan(-β1, α1)

    # (Optional) check p2 consistency with the same spiral formula.

    # -- 5. Build the combined trajectory from n = -M to n = N-1
    total_len = N + M                   # total points = M backward + N forward
    trajectory = Matrix{Float64}(undef, total_len, d)

    # We'll store indices as i=1..total_len, but map i => n = i-1 - M
    # so that i=1 -> n=-M, i=2 -> n=-M+1, ..., i=M+1 -> n=0, ..., i=total_len -> n=N-1
    for i in 1:total_len
        n = i - 1 - M   # integer from -M to N-1
        rn = r^n       # but watch out: if n < 0, r^n = 1 / r^|n|
        # y_n = ρ r^n [ cos(nθ + φ) a - sin(nθ + φ) b ]
        c = ρ * (rn) * cos(n*θ + φ)
        s = ρ * (rn) * sin(n*θ + φ)
        y_n = c .* a .- s .* b
        trajectory[i, :] = x_star .+ y_n
    end

    return trajectory
end

function fit_spiral_and_generate(
    λ::Complex,
    v::Vector{ComplexF64},
    x_star::Vector{Float64},
    data::Vector{Tuple{Int,Vector{Float64}}},  # e.g. [(n1, x_n1), (n2, x_n2), ...]
    N::Int,
    M::Int;
    num_phi::Int=200
)

    # 1. Decompose λ => r, θ
    r = abs(λ)
    θ = angle(λ)

    # 2. Decompose v => a + i*b
    a = real(v)
    b = imag(v)
    d = length(a)

    # 3. Convert data => p_i = x_{n_i} - x_star
    #    We'll store (n_i, p_i).
    data_shifted = [ (ni, xi .- x_star) for (ni, xi) in data ]

    # 4. Define a function that, for given φ,
    #    solves for the best ρ in linear least squares,
    #    and returns sum of squared errors + that ρ.
    function cost_and_rho_for_phi(phi::Float64)
        # We want to minimize sum_i || p_i - ρ * R_i(phi) ||^2,
        # where R_i(phi) = r^(n_i) [cos(n_i*θ + φ)*a - sin(n_i*θ + φ)*b].
        #
        # The best ρ in least squares is
        #   ρ = (Σ_i R_i(phi)·p_i) / (Σ_i ||R_i(phi)||^2).
        numerator = 0.0
        denominator = 0.0
        for (ni, pi) in data_shifted
            rn = r^ni
            c = rn * cos(ni*θ + phi)
            s = rn * sin(ni*θ + phi)
            Ri = c .* a .- s .* b   # R_i(phi)
            numerator   += dot(Ri, pi)
            denominator += dot(Ri, Ri)
        end

        # If denominator = 0, we can't solve for ρ. Return something large.
        if abs(denominator) < 1e-14
            return (1e15, 0.0)
        end

        rho_best = numerator / denominator

        # Now compute sum of squared errors with that rho_best
        sse = 0.0
        for (ni, pi) in data_shifted
            rn = r^ni
            c = rn * cos(ni*θ + phi)
            s = rn * sin(ni*θ + phi)
            Ri = c .* a .- s .* b
            diff = pi .- rho_best .* Ri
            sse += dot(diff, diff)
        end

        return (sse, rho_best)
    end

    # 5. Search for φ in a coarse grid, [-π, π]
    #    We pick the φ that yields the minimal sum of squared errors.
    φ_candidates = range(-pi, pi, length=num_phi)
    best_sse   = Inf
    best_phi   = 0.0
    best_rho   = 0.0

    for φ_try in φ_candidates
        (this_sse, this_rho) = cost_and_rho_for_phi(φ_try)
        if this_sse < best_sse
            best_sse = this_sse
            best_phi = φ_try
            best_rho = this_rho
        end
    end

    # 6. Having best φ, we might do a small local refinement.
    #    For brevity, we skip that. 
    #    If we wanted more precision, we could do a narrower local search 
    #    or use an optimization package.

    # 7. Now build the final trajectory for n = -M..N-1
    total_len = N + M
    traj = Matrix{Float64}(undef, total_len, d)

    for i in 1:total_len
        n = i - 1 - M   # from -M to N-1
        rn = r^n
        c = best_rho * rn * cos(n*θ + best_phi)
        s = best_rho * rn * sin(n*θ + best_phi)
        # y_n in shifted coords
        y_n = c .* a .- s .* b
        # x_n in original coords
        traj[i, :] = x_star .+ y_n
    end

    return (traj, best_rho, best_phi)
end
function matrix_to_data_tuples(mat::Matrix{Float64}) 
    # mat has size k×(d+1)
    k, dplus1 = size(mat)
    d = dplus1 - 1
    data = Vector{Tuple{Int, Vector{Float64}}}(undef, k)
    for i in 1:k
        n_i = Int(round(mat[i, 1]))             # time index
        x_i = mat[i, 2:end]                     # slice row for the state
        data[i] = (n_i, collect(x_i))           # ensure it's Vector{Float64}
    end
    return data
end



ar, br, al, bl, c, d, h2, h1 = [1.26,-0.71,-0.39,0.91,-0.44,0.56,0.62,-0.28]
a11=al;w11=ar-a11;a21=bl;w21=br-a21;a12=c;a22=d;w12=w22=0
A_L=[[al c]; [bl d]]
A_R=[[ar c]; [br d]]
A = [[a11 a12]; [a21 a22]]
W = [[w11 w12]; [w21 w22]]
h = [[h1]; [h2]]

res=find_cycles(A,W,h,5,outer_loop_iterations=10,inner_loop_iterations=500)
println(res)

fontstyle = "Computer modern"
tickfontsize = 23
markersize = 6
linewidth = 20
alpha = 0.4

stab_pointL = res[1][1][1][1][:]
sadd_pointR = res[1][1][2][1][:]

plot()
plo=plot(legend=false,xlims=(-1,1),ylims=(-1,1),size=(600,400),xtickfont=font(fontstyle, tickfontsize),
ytickfont=font(fontstyle, tickfontsize),xguidefontsize=28,yguidefontsize=28,legendfont=font(fontstyle, 22),linewidth=5,margin=7Plots.mm)
plot!(plo, xlims=(-0.75,1.25),ylims=(-0.5,1.2))

plot!(plo, xlabel="\$x_1\$", ylabel="\$x_2\$")

#left hemisphere
F_L=eigen(A_L)
F_R=eigen(A_R)
λ=F_L.values[1]
v=F_L.vectors[:,1] 

fold_point = [-0.528373747811043, 0.9361120426686002]
trajectory = spiral_trajectory_with_shift(λ,v,fold_point,stab_pointL,50,0)
plot_point=sadd_pointR+real(F_R.vectors[:,2]) #glue spiral trajectory together with the rest
trajectory = hcat(plot_point,trajectory')'

x=trajectory[:,1]
y=trajectory[:,2]


plot!(plo,x, y,color="indianred",linewidth=linewidth,alpha=alpha)
display(plo)


#stable manifold#
direction = [real(F_R.vectors[1,1]), real(F_R.vectors[2,1])]  
extend_and_plot_line!(plo, sadd_pointR, direction, color=:black, alpha=alpha)


#savefig("Graphics/Spiral_plot_wide.pdf")


F_R=eigen(A_R)
#plo=plot(legend=false)
#perturbe in unstable eigendirections
trajs=[]
for i=1:40
    z_start = sadd_pointR + real(F_R.vectors[:,2]).* (rand() * 2 - 1)* 0.01
    traj=mapreduce(permutedims,vcat,get_latent_time_series(500, A, W, h,2; z_0=z_start))
    push!(trajs,traj)
    scatter!(plo,traj[:,1],traj[:,2],color="red",marker=markersize)
end
display(plo)

T = 100

det_L=det(A_L)
det_R=det(A_R)
# Generate a time series of length 100
T = 1000

#plo=plot(legend=false)
for i=1:10
    x0 = sadd_pointR[1] + real(F_R.vectors[1,1]).*(rand() * 2 - 1)* 0.01
    y0 = sadd_pointR[2] + real(F_R.vectors[2,1]).*(rand() * 2 - 1)* 0.01
    x_series, y_series = backward_map(x0, y0, A_L, A_R, h, det_L, det_R, T,d,c)
    scatter!(plo,x_series,y_series,color="black",lsw=0,marker=markersize)
end
display(plo)

scatter!(plo,[stab_pointL[1], sadd_pointR[1]],[stab_pointL[2], sadd_pointR[2]],color="green",marker=(:circle,10))


lens!([-0.4,-0.37], [0.54,0.62],
inset=(1, bbox(0.1, 0.5, 0.4, 0.4)))#, tickfont = font(fontstyle, 5#))#tickfontsize-5

display(plo)


#savefig("Graphics/Figure2_B.pdf")

