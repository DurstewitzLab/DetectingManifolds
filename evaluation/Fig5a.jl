using FindManifolds
using SCYFI
using LinearAlgebra
using Plots
using Arblib 
using LaTeXStrings
setprecision(256)
gr()

"""
Reconstructing Plots from paper and adding stable manifolds
"""
#ar=1.5; br=-1.58; al=-1.67; bl=-0.9; c=0.6; d=0.1; h2=-0.1; h1=-0.13
#ar=1.5; br=-1.58; al=-1.67; bl=-0.9; c=0.6; d=0.1; h2=-0.1; h1=-0.13
#the others are unstable!
#al=0.31; bl=-.6; ar=-1.1; br=-1.54; c=0.9; d=0.3; h1=1.; h2=0.0
ar=1.5; br=-0.75; al=-1.77; bl=-0.9; c=0.6; d=0.15; h2=-0.4; h1=-0.7
a11=al;w11=ar-a11;a21=bl;w21=br-a21;a12=c;a22=d;w12=w22=0


A = [[a11 a12]; [a21 a22]]
W = [[w11 w12]; [w21 w22]]
h = [[h1]; [h2]]
res=find_cycles(A,W,h,1,outer_loop_iterations=10,inner_loop_iterations=500)
D=Diagonal(res[1][1][1][1] .> 0)
e = (A + W * D) 
F=eigen(e) 
plo=plot(legend=false)
#perturbe in unstable eigendirections
idx1=findall(abs.(F.values) .< 1)[1]
idx2=findall(abs.(F.values) .>1)[1]
for i=1:200
    z_start = res[1][1][1][1] + real(F.vectors[:,idx2]).* rand()* 0.0001
    traj=mapreduce(permutedims,vcat,get_latent_time_series(2000, A, W, h,z_start))
    scatter!(plo,traj[:,1],traj[:,2],color="red",markerstrokewidth=0)
end
for i=1:10000
    z_start = res[1][1][1][1] + real(F.vectors[:,idx1]).* rand()* 0.0001
    traj_,D_pool = get_latent_time_series_backwards(10,A, W, h, 2, 2; z_0= BigFloat.(z_start),D_pool=[])
    traj=mapreduce(permutedims,vcat,traj_) 
    scatter!(plo,traj[:,1],traj[:,2],color="black",markerstrokewidth=0)
end
scatter!(plo,[res[1][1][1][1][1]],[res[1][1][1][1][2]],color="green",marker=(10),legend=false,xtickfont=font(25),ytickfont=font(25),xguidefontsize=30,yguidefontsize=30,margin=5Plots.mm,bottom_margin=5Plots.mm)
#xlims!((-2,3))
#ylims!((-6,2))
xlims!((-2.5,2.5))
ylims!((-2.5,2.5))
xlabel!(plo,L"x_1")
ylabel!(plo,L"x_2")

#for i=1:5
#    scatter!(plo,[res[1][5][3][i][1]],[res[1][5][3][i][2]],color="orange",marker=(:star,15))
#end
display(plo)
#savefig(plo,"plot1.png")
#savefig(plo,"homoclinic orbit.png")