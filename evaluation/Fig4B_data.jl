using FindManifolds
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
Random.seed!(42)

#plotlyjs()

# read in data
data=npzread("data/decision_making3.npy")
model=npzread("data/Decision-test/127/checkpoints/model_20000.npz")  #best so far 013+ 124 model=npzread("W:/group_theoretische_neuro/share/ALRNN/Decision-test/009/checkpoints/model_20000.npz")
A=diagm(model["A"])
W=model["W"]
h=model["h"]
num_relus=model["num_relus"]
dims = size(A)[1]

#visualize data
plo=plot(legend=false)
for i = 1:20
    plot!(plo,data[:,1,i],data[:,2,i],data[:,3,i],color="blue")
end

#find saddles
res=find_cycles(A,W,h,num_relus,1,outer_loop_iterations=200,inner_loop_iterations=2000)
id=2  #selet the ID of the saddle
scatter!(plo,[res[1][1][id][1][1]],[res[1][1][id][1][2]],[res[1][1][id][1][3]],legend=false,color="pink")
display(plo)

fp_points = [
    res[1][1][1][1],  # first stable FP
    res[1][1][2][1],  # second stable FP
    res[1][1][3][1]   # third stable FP
]


fp_points[3]
#npzwrite("Decision-test/127/checkpoints/fp_points.npz", Dict("fp_points" => hcat(fp_points...)))
#println("Saved stable FP points to Decision-test/127/checkpoints/fp_points.npz")

#sample points on the stable manifold
D_pool=[]
plotted_points = []
min_distance = 0.1
D=Diagonal(vcat(ones(dims-num_relus),res[1][1][id][1][end-(num_relus-1):end].>0))
e = (A + W * D) 
F=eigen(e) 
idx_stable=findall(abs.(F.values) .< 1)
idx_unstable=findall(abs.(F.values) .> 1)
D_pool=[]
#z_start_ = initialize_on_manifold(F, res, id, idx_stable)
#z_start_=copy(z_start)
for i=1:1000
    for factor=[0.2,0.1,0.08]#,0.01,0.005]#,0.001]#0.0001]
        # perturb in the subspace spanned by the stable eigenvectors:
        z_start = res[1][1][id][1]
        for idx_s in idx_stable
            z_start += real(F.vectors[:,idx_s]).* (rand() * 2 - 1) * factor*1/(abs.(F.values[idx_s]))#Scale with eigenvalue to enhance slow eigendirections #* (3-norm(real(F.vectors[:,idx_s])[begin:3]))#*max(abs.(F.values[idx_s]),0.1) #perturbe into slow eigendiretions more 
        end
        #z_start=z_start_[i]
        traj_,D_pool = get_latent_time_series_backwards(10, Matrix(Diagonal(A)), W, h, 2, num_relus; z_0= Float32.(z_start),D_pool)
        traj=mapreduce(permutedims,vcat,traj_)           

        filtered_traj = Float64.(traj[vec(all(abs.(traj[:,:3]) .<= 1, dims=2)), :])#Float64.(traj)# Float64.(traj[vec(all(abs.(traj[:,:3]) .<= 10, dims=2)), :])
        for j in 1:size(filtered_traj, 1)
            point = filtered_traj[j, :]
            push!(plotted_points, point)
            if all(euclidean_distance(point[:3], plotted_point) > min_distance for plotted_point in plotted_points)
                scatter!(plo, [point[1]], [point[2]], [point[3]], color = "black", marker = (3))
            end
        end   
        
    end
end
# for i=1:50
# # Try perturbing in every single eigendirection exclusively
#     for factor=[0.0001]
#         # perturb in the subspace spanned by the stable eigenvectors:
        
#         for idx_s in idx_stable
#             z_start = res[1][1][id][1]
#             z_start += real(F.vectors[:,idx_s]).* (rand() * 2 - 1) * factor*1/(abs.(F.values[idx_s]))#Scale with eigenvalue to enhance slow eigendirections #* (3-norm(real(F.vectors[:,idx_s])[begin:3]))#*max(abs.(F.values[idx_s]),0.1) #perturbe into slow eigendiretions more 
        
#             traj_,D_pool = get_latent_time_series_backwards(10, Matrix(Diagonal(A)), W, h, 2, num_relus; z_0= BigFloat.(z_start),D_pool)
#             traj=mapreduce(permutedims,vcat,traj_)           

#             filtered_traj = Float64.(traj[vec(all(abs.(traj[:,:3]) .<= 1, dims=2)), :])#Float64.(traj)# Float64.(traj[vec(all(abs.(traj[:,:3]) .<= 10, dims=2)), :])
#             for j in 1:size(filtered_traj, 1)
#                 point = filtered_traj[j, :]
#                 push!(plotted_points, point)
#                 if all(euclidean_distance(point[:3], plotted_point) > min_distance for plotted_point in plotted_points)
#                     scatter!(plo, [point[1]], [point[2]], [point[3]], color = "black", marker = (3))
#                 end
#             end   
#         end
#     end  
# end   
xlims!(plo,(0,1))
ylims!(plo,(0,1))
zlims!(plo,(0,1))
display(plo)

#sort the points by quadrant
num_distr = []
points_by_num = Dict{Int, Vector{Any}}()  # Dictionary to store points with same number

for i=1:length(plotted_points)
    num = reduce((x,y) -> x << 1 | y, plotted_points[i][end-(num_relus-1):end].>0)
    num_int = Int(num)
    push!(num_distr, num_int) 
    # Add point to dictionary, creating new vector if number hasn't been seen before
    if !haskey(points_by_num, num_int)
        points_by_num[num_int] = []
    end
    push!(points_by_num[num_int], plotted_points[i])
end

#potentially visualizeas histogram
#histogram(num_distr,bins=10000)
println("Linear subregions visited ",length(unique(num_distr)))

#save the points used for the paper plot
#npzwrite("Decision-test/127/checkpoints/stable_manifold.npz",Dict("plotted_points"=>hcat(plotted_points...)))
#plotted_points=npzread("Decision-test/127/checkpoints/stable_manifold.npz")["plotted_points"]

gr()
display(plo)
#visualize the points
plo=plot3d(
    xlabel="X",
    ylabel="Y",
    zlabel="Z",
    camera=(121,133),  # Adjust viewing angle
    size=(800, 600),  # Larger plot size
    margin=5Plots.mm,legend=false)
for i = 1:20
    plot!(plo,data[100:end,1,i],data[100:end,2,i],data[100:end,3,i],color="blue")
end
scatter!(plo,[res[1][1][1][1][1]],[res[1][1][1][1][2]],[res[1][1][1][1][3]],legend=false,color="green")
scatter!(plo,[res[1][1][2][1][1]],[res[1][1][2][1][2]],[res[1][1][2][1][3]],legend=false,color="green")
scatter!(plo,[res[1][1][3][1][1]],[res[1][1][3][1][2]],[res[1][1][3][1][3]],legend=false,color="green")

#only use the linear subregions with enough points
filtered_points = filter_by_points(points_by_num, 30)

#go through the quadrants, cluster the points there; do a PCA to find out the dimensionality of the manifold; and fit a hyperplane
#Then project the hypetrplane onto the 3D space
#projection matrix onto first 3 dimensions (readout neurons)
P = zeros(3, 15)
P[1, 1] = 1.0  
P[2, 2] = 1.0   
P[3, 3] = 1.0

xrange = range(0.,stop=0.8, length=100)
yrange = range(0.,stop=0.8, length=100)
t_range = range(0, 0.8, length=100)  # Adjust range as needed
surfaces_dict = Dict{Int, Dict{String, Any}}()
plane_count=0
for key in keys(filtered_points)
    binary_array = [(Int(key) >> i) & 1 for i in 0:(num_relus-1)]
# Reverse the array since the original used points from end to end-(num_relus-1)
    reverse!(binary_array)
    # Convert to boolean array to match the original .>0 comparison
    bool_array = convert.(Bool, binary_array)
    e = (A + W * Diagonal(vcat(ones(dims-num_relus),bool_array))) 
    F=eigen(e) 
    idx_stable=findall(abs.(F.values) .< 1)
    idx_unstable=findall(abs.(F.values) .> 1)
    println("unstable eigenvalues: ",abs.(F.values[idx_unstable]))
    println("stable eigenvalues: ",abs.(F.values[idx_stable]))#
    
    println("key: $key, points: $(length(filtered_points[key]))")
    res_=analyze_clustered_pca(Matrix((P*Matrix(hcat(points_by_num[key]...)))'), variance_threshold=0.95)
    colors = [:red,:green,:blue,:yellow,:purple,:orange,:brown,:black,:pink,:cyan,:magenta,:lightgreen,:lightblue,:lightyellow,:lightpink,:lightcyan]
    for inde=1:length(res_)
        println("Cluster number $inde")
        println("Number of points in cluster ", res_[inde][end])
        println("PCA dimension ",res_[inde][1])
        println("")
        #if res_[inde][1]==2
            #make a scatter plot for all points in a cluster with a random color
            #define 20 distinct colors
            
            #for i in 1:res_[inde][end]
            #    scatter!(plo,[res_[inde][5][i,:][1]],[res_[inde][5][i,:][2]],[res_[inde][5][i,:][3]],legend=false,color=colors[(plane_count+1)%length(colors)])
            #end
        basis_vecs_3D = res_[inde][2]
        println("Basis vectors: ",basis_vecs_3D)
        support_vector = mean(res_[inde][end-1],dims=1)'
        plane_normal =res_[inde][3]'# cross(basis_vecs_3D[:,1],basis_vecs_3D[:,2])# P * res_[inde][3]'# #cross(basis_vecs_3D[:,1],basis_vecs_3D[:,2])# P * res_[inde][3]'
        println("Plane normal: ",plane_normal)
        #for idx_s =1:size(basis_vecs_3D,2)
        #    plot!(plo,[res[1][1][id][1][1],res[1][1][id][1][1]+real(basis_vecs_3D[:,idx_s])[1]],[res[1][1][id][1][2],res[1][1][id][1][2]+real(F.vectors[:,idx_s])[2]],[res[1][1][id][1][3],res[1][1][id][1][3]+real(basis_vecs_3D[:,idx_s])[3]],color=colors[plane_count+1],linewidth=20) #perturbe into slow eigendiretions more 
        #end
        # fit hyperplane and project it onto the 3D space; we have the basis vectors of every hyperplane in every subregion 
        a, b, c = plane_normal
        d = dot(plane_normal, support_vector)
        zrange = (d .- a * xrange' .- b * yrange) / c
        #surface!(plo,xrange, yrange, zrange,color=colors[plane_count+1],alpha=.4)
        surface!(plo,xrange, yrange, zrange,color="black",alpha=0.2, lighting=true)
        surfaces_dict[plane_count + 1] = Dict("x" => xrange, "y" => yrange, "z" => zrange)
        plane_count+=1
            """ We know the manifold must be 2D in this projection so we will take the first two principle components"""
        #elseif res_[inde][1]==1
            #plot line in 3D
            #support_vector =mean(res_[inde][end-1],dims=1)'
            #line_direction =res_[inde][4]'
            #println("line " ,size(line_direction))
            #for i in 1:res_[inde][end]
            #    scatter!(plo,[res_[inde][5][i,:][1]],[res_[inde][5][i,:][2]],[res_[inde][5][i,:][3]],legend=false,color=colors[(plane_count+1)%length(colors)])
            #end

            
            # Plot the line
            #plot!(plo,[support_vector[1],support_vector[1]+line_direction[1]*20],[support_vector[2],support_vector[2]+line_direction[2]*20],[support_vector[3],support_vector[3]+line_direction[3]*20],color= color=colors[(plane_count+1)%length(colors)],linewidth=10)
            #plot!(plo,[support_vector[1],support_vector[1]+line_direction[1]*1],[support_vector[2],support_vector[2]+line_direction[2]*1],[support_vector[3],support_vector[3]+line_direction[3]*1],color= "black",linewidth=3,alpha=0.3)


            #plane_count+=1
        #end
    end
end
flat_surfaces = Dict{String, Any}()

for (k, surf) in surfaces_dict
    # Convert the surface number key to string (if needed)
    flat_surfaces["surface_$(k)_x"] = surf["x"]
    flat_surfaces["surface_$(k)_y"] = surf["y"]
    flat_surfaces["surface_$(k)_z"] = surf["z"]
end

# Save the flattened dictionary using npzwrite.
npzwrite("Decision-test/127/checkpoints/surfaces_flat.npz", flat_surfaces)
println("Saved flattened surfaces to Decision-test/127/checkpoints/surfaces_flat.npz")
#vec_1=[0.38047376985915693 0.557489931717284 -0.7378649513854274; -0.8874262775775875 -0.004413703278580539 -0.46092854227977165; -0.26021973851717667 0.830171967279808 0.49305191656541153]
# visualize the third vector
#plot!(plo,[res[1][1][id][1][1],res[1][1][id][1][1]+vec_1[1,3]*50],[res[1][1][id][1][2],res[1][1][id][1][2]+vec_1[2,3]*50],[res[1][1][id][1][3],res[1][1][id][1][3]+vec_1[3,3]*50],color="black",linewidth=10)
println("Number of planes: $plane_count")
xlims!(plo,(0.25,0.75))
ylims!(plo,(0.25,0.75))
zlims!(plo,(0.25,0.75))
light = [1.0, 1.0, 1.0]
#go through all camera angle combinations to find the best one and add the positions to the title, store them all
# for i=1:10:360
#     for j=1:10:360
#         plot!(plo,camera=(i,j),title="Camera angle: $i, $j")
#         savefig(plo,"Decision-test/127/checkpoints/3D_plot_$i-$j.png")
#         #display(plo)
#     end
# end
plot!(plo,camera=(135,351),showaxis = false)


scatter!(plo,[res[1][1][1][1][1]],[res[1][1][1][1][2]],[res[1][1][1][1][3]],legend=false,color="green",marker=10)
scatter!(plo,[res[1][1][2][1][1]],[res[1][1][2][1][2]],[res[1][1][2][1][3]],legend=false,color="green",marker=10)
scatter!(plo,[res[1][1][3][1][1]],[res[1][1][3][1][2]],[res[1][1][3][1][3]],legend=false,color="green",m=(10,:white,stroke(6,"green")))
savefig(plo,"Decision-making.png")
savefig(plo,"Decision-making.svg")
display(plo)






# plane_count=0
# for key in keys(filtered_points)
    
#     println("key: $key, points: $(length(filtered_points[key]))")
#     res_=analyze_clustered_pca(Matrix(hcat(points_by_num[key]...)'), variance_threshold=0.97)
#     colors = [:red,:green,:blue,:yellow,:purple,:orange,:brown,:black,:pink,:cyan,:magenta,:lightgreen,:lightblue,:lightyellow,:lightpurple,:lightorange,:lightbrown,:lightpink,:lightcyan,:lightmagenta]
#     for inde=1:length(res_)
#         println("Cluster number $inde")
#         println("Number of points in cluster ", res_[inde][end])
#         println("PCA dimension ",res_[inde][1])
#         println("")
#         if res_[inde][1]==2
#             #make a scatter plot for all points in a cluster with a random color
#             #define 20 distinct colors
            
#             for i in 1:res_[inde][end]
#                 scatter!(plo,[res_[inde][5][i,:][1]],[res_[inde][5][i,:][2]],[res_[inde][5][i,:][3]],legend=false,color=colors[plane_count+1])
#             end
#             basis_vecs_3D = P   * res_[inde][2]
#             support_vector = P* mean(res_[inde][end-1],dims=1)'
#             plane_normal = cross(basis_vecs_3D[:,1],basis_vecs_3D[:,2])# P * res_[inde][3]'

#             for idx_s =1:size(basis_vecs_3D,2)
#                 plot!(plo,[res[1][1][id][1][1],res[1][1][id][1][1]+real(basis_vecs_3D[:,idx_s])[1]],[res[1][1][id][1][2],res[1][1][id][1][2]+real(F.vectors[:,idx_s])[2]],[res[1][1][id][1][3],res[1][1][id][1][3]+real(basis_vecs_3D[:,idx_s])[3]],color=colors[plane_count+1],linewidth=20) #perturbe into slow eigendiretions more 
#             end
#             # fit hyperplane and project it onto the 3D space; we have the basis vectors of every hyperplane in every subregion 
#             a, b, c = plane_normal
#             d = dot(plane_normal, support_vector)
#             zrange = (d .- a * xrange' .- b * yrange) / c
#             surface!(plo,xrange, yrange, zrange,color=colors[plane_count+1],alpha=.4, camera = (155,30))
#             plane_count+=1
#         elseif res_[inde]==2
#             #plot line in 3D
#             continue           

#         end
#     end
# end