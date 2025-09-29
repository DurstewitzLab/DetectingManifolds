using SCYFI
using LinearAlgebra
using Plots
using Arblib 
using JSON
setprecision(256)
gr()

using Unitful, Latexify


default(grid=true, ; # Plots defaults

    fontfamily="Computer modern",

    label="" # only explicit legend entries

    )

set_default(; # Latexify defaults

    #unitformat=:slash # in case you want `m/s'

    )
# Take the result from main.jl, find the unstable eigendirections and perturbe the system out of the saddle into that direction by a tiny amount
# propagate by drawing the trajectory 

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


ar = 1.2
br = -1.8
al = -0.3
bl = -0.9
c = -1.5
d = 1
h2 = -0.1
h1 = -0.13


a11=al;w11=ar-a11;a21=bl;w21=br-a21;a12=c;a22=d;w12=w22=0


A_L=[[al c]; [bl d]]
A_R=[[ar c]; [br d]]
A = [[a11 a12]; [a21 a22]]
W = [[w11 w12]; [w21 w22]]
h = [[h1]; [h2]]


F_L=eigen(A_L)
F_R=eigen(A_R)

res=find_cycles(A,W,h,5,outer_loop_iterations=10,inner_loop_iterations=500)
println(res)

saddle_point = res[1][1][1][1][:]
# Initial conditions
x0 = res[1][1][1][1][1]
y0 = res[1][1][1][1][2]

fontstyle = "Computer modern"
tickfontsize = 23
markersize = 6
linewidth = 20
alpha = 0.4

# Generate a time series of length 100
T = 20

plo=plot(legend=false,xlims=(-5,5),ylims=(-5,5),size=(600,400),xtickfont=font(fontstyle, tickfontsize), ytickfont=font(fontstyle, tickfontsize),
xguidefontsize=28,yguidefontsize=28,legendfont=font(fontstyle, 22),linewidth=5,margin=7Plots.mm)

plot!(plo, xlabel="\$x_1\$", ylabel="\$x_2\$")

extend_and_plot_line!(plo, saddle_point, -1. *real.(F_L.vectors[:,2]), color=:indianred,alpha=alpha)
extend_and_plot_line!(plo,  [0.6467838947980808,-0.8171744806329365], 1. *real(F_R.vectors[:,2]), color=:indianred,alpha=alpha)

F_LR = eigen(A_L*A_R)
F_RL = eigen(A_R*A_L)

extend_and_plot_line!(plo, saddle_point, real.(F_RL.vectors[:,1]), color=:black,alpha=alpha)
extend_and_plot_line!(plo, [ 0.00802422503958898, 0.20636999579849621], real.(F_LR.vectors[:,1]), color=:black,alpha=alpha)


for i=1:20
    x0 =  saddle_point[1] + real(F_L.vectors[1,2]).*(rand() * 2 - 1)* 0.001
    y0 = saddle_point[2] + real(F_L.vectors[2,2]).* (rand() * 2 - 1)* 0.001
    x_series, y_series = forward_map(x0, y0, A_L, A_R, h, T)
    scatter!(plo,x_series,y_series,color="red",lsw=0,marker=markersize)
end
display(plo)


#stable manifold plot

#(xk1, yk1, A_L, A_R, h, det_L, det_R, T)
det_L=det(A_L)
det_R=det(A_R)
# Generate a time series of length 100
T = 1000
#plo=plot(legend=false)
for i=1:10
    x0 = saddle_point[1] + real(F_L.vectors[1,2]).* (rand()* 2 - 1)* 0.001
    y0 = saddle_point[2] + real(F_L.vectors[2,2]).* (rand()* 2 - 1)* 0.001
    x_series, y_series = backward_map(x0, y0, A_L, A_R, h, det_L, det_R, T,d,c)
    scatter!(plo,x_series,y_series,color="black",lsw=0,marker=markersize)
end

scatter!(plo,[saddle_point[1]],[saddle_point[2]],color="green",marker=(:circle,10))

display(plo)

#savefig("Graphics/Figure2_A.pdf")


