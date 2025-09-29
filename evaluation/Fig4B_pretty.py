import re
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from skimage.measure import find_contours

# Set default template for a clean, publication-quality look
pio.templates.default = "plotly_white"

# ============================
# 1. Load Data
# ============================

# Load the raw trajectory data (assumed shape: [T, 3, n_curves])
trajectory_data = np.load("data/decision_making3.npy")
n_curves = trajectory_data.shape[2]

#load trajectories for grant
generated_traj=np.load("data/Decision-test/127/checkpoints/trajectories_grant.npy")
generated_traj=generated_traj[30:,:]
# Load the stable manifold points.
# We assume the saved array has shape (3, n_points); if it is transposed, you can adjust.
manifold_npz = np.load("data/Decision-test/127/checkpoints/stable_manifold.npz")
stable_manifold = manifold_npz["plotted_points"]  # shape assumed to be (3, n_points)
fp_npz = np.load("data/Decision-test/127/checkpoints/fp_points.npz")
fp_points = fp_npz["fp_points"]  # shape assumed to be (3, n_stable_fp)


# Load the flattened surface (hyperplane) data.
flat_surfaces = np.load("data/Decision-test/127/checkpoints/surfaces_flat.npz", allow_pickle=True)

# ============================
# 2. Reassemble Surface Data
# ============================
# We expect keys of the form "surface_<id>_x", "surface_<id>_y", "surface_<id>_z".
surfaces = {}  # Dictionary to hold reassembled surfaces.
for key in flat_surfaces.files:
    m = re.match(r"surface_(\d+)_(x|y|z)", key)
    if m:
        surface_id = m.group(1)
        coord = m.group(2)
        if surface_id not in surfaces:
            surfaces[surface_id] = {}
        surfaces[surface_id][coord] = np.array(flat_surfaces[key])

# ============================
# 3. Create the Plot
# ============================
fig = go.Figure()

#(A) Add trajectory curves (blue lines).
for i in range(min(20, n_curves)):
    traj = trajectory_data[:, :, i]  # shape: [T, 3]
    fig.add_trace(go.Scatter3d(
        x=traj[100:, 0],
        y=traj[100:, 1],
        z=traj[100:, 2],
        mode='lines',
        line=dict(color='blue', width=2),
        name=f"Trajectory {i+1}",
        showlegend=False
    ))
""" For Grant"""
# for i in range(min(10, n_curves)):
#     traj = generated_traj[:, :, i]  # shape: [T, 3]
#     #scatter first point
#     # fig.add_trace(go.Scatter3d(
#     #     x=[traj[0, 0]],  # Wrap in list
#     #     y=[traj[0, 1]],  # Wrap in list
#     #     z=[traj[0, 2]],  # Wrap in list
#     #     mode='markers',
#     #     marker=dict(color='blue', size=10),
#     # ))
#     fig.add_trace(go.Scatter3d(
#         x=traj[0:, 0],
#         y=traj[0:, 1],
#         z=traj[0:, 2],
#         mode='lines',
#         line=dict(color='blue', width=1),
#         name=f"Trajectory {i+1}",
#         showlegend=False
#     ))

# (B) Mark the saddle point.
fig.add_trace(go.Scatter3d(
    x=[fp_points[:,2][0]],
    y=[fp_points[:,2][1]],
    z=[fp_points[:,2][2]],
    mode='markers',
    marker=dict(
        symbol='circle',
        size=10,
        color='green',  # half transparent green fill
        line=dict(color='green', width=2)  # solid green border
    ),
    name="Saddle Points"
))
fig.add_trace(go.Scatter3d(
    x=[fp_points[:,0][0]],
    y=[fp_points[:,0][1]],
    z=[fp_points[:,0][2]],
    mode='markers',
    marker=dict(
        symbol='circle',
        size=20,
        color='green',  # half transparent green fill
        #line=dict(color='green', width=2)  # solid green border
    ),
   # name="Saddle Points"
))
fig.add_trace(go.Scatter3d(
    x=[fp_points[:,1][0]],
    y=[fp_points[:,1][1]],
    z=[fp_points[:,1][2]],
    mode='markers',
    marker=dict(
        symbol='circle',
        size=20,
        color='green',  # half transparent green fill
        #line=dict(color='green', width=2)  # solid green border
    ),
    #name="Saddle Points"
))

# # (C) Plot the stable manifold points.
# fig.add_trace(go.Scatter3d(
#     x=stable_manifold[0, :],
#     y=stable_manifold[1, :],
#     z=stable_manifold[2, :],
#     mode='markers',
#     marker=dict(color='black', size=3),
#     name="Stable Manifold",
#     showlegend=True
# ))

# (D) For each reassembled surface, add the surface trace and overlay its border.
for surface_id, surf_data in surfaces.items():
    if all(k in surf_data for k in ['x', 'y', 'z']):
        # Assume x and y are 1D arrays and z is a 2D array of shape (len(y), len(x))
        x = surf_data['x']
        y = surf_data['y']
        z = surf_data['z']
        
        # Add the surface trace: uniform gray with subtle lighting.
        fig.add_trace(go.Surface(
            x=x,
            y=y,
            z=z,
            opacity=0.4,
            colorscale=[[0, "gray"], [1, "gray"]],
            cmin=0, cmax=1,
            showscale=False,
            lighting=dict(
                ambient=0.7,
                diffuse=0.8,
                specular=0.3,
                roughness=0.9,
                fresnel=0.1
            ),
            lightposition=dict(
                x=100,
                y=200,
                z=0
            ),
            name=f"Surface {surface_id}"
        ))
        
        # Compute border along x and y as before.
        X = np.array(x)
        Y = np.array(y)
        Z = np.array(z)  # shape (len(Y), len(X))
        
        # Top border (first row).
        top_x = X
        top_y = np.full_like(X, Y[0])
        top_z = Z[0, :]
        # Bottom border (last row, reversed).
        bottom_x = X[::-1]
        bottom_y = np.full_like(bottom_x, Y[-1])
        bottom_z = Z[-1, ::-1]
        # Left border (first column, excluding top and bottom).
        if len(Y) > 2:
            left_y = Y[1:-1]
            left_x = np.full_like(left_y, X[0])
            left_z = Z[1:-1, 0]
        else:
            left_x, left_y, left_z = np.array([]), np.array([]), np.array([])
        # Right border (last column, excluding top and bottom, reversed).
        if len(Y) > 2:
            right_y = Y[1:-1][::-1]
            right_x = np.full_like(right_y, X[-1])
            right_z = Z[1:-1, -1][::-1]
        else:
            right_x, right_y, right_z = np.array([]), np.array([]), np.array([])
        
        border_x = np.concatenate([top_x, right_x, bottom_x, left_x])
        border_y = np.concatenate([top_y, right_y, bottom_y, left_y])
        border_z = np.concatenate([top_z, right_z, bottom_z, left_z])
        # Close the border loop.
        border_x = np.append(border_x, top_x[0])
        border_y = np.append(border_y, top_y[0])
        border_z = np.append(border_z, top_z[0])
        
        fig.add_trace(go.Scatter3d(
            x=border_x,
            y=border_y,
            z=border_z,
            mode='lines',
            line=dict(color='black', width=5),
            showlegend=False
        ))
        
        # ----- Now add borders for where the z-axis is crossed -----
        # Here we use find_contours on the z array to extract contours at the z-limits.
        # We assume fixed axis limits (adjust as needed):
        ax_zmin, ax_zmax = 0.3, 0.7  # For example.
        
        # Find contours at the lower z limit.
        contours_lower = find_contours(Z, level=ax_zmin)
        for contour in contours_lower:
            # contour has shape (N, 2) with (row, col) coordinates.
            # Map row and col indices to actual x and y using linear interpolation.
            contour_x = np.interp(contour[:, 1], [0, len(X)-1], [X[0], X[-1]])
            contour_y = np.interp(contour[:, 0], [0, len(Y)-1], [Y[0], Y[-1]])
            # Set z to the lower limit.
            contour_z = np.full_like(contour_x, ax_zmin)
            # Add this contour as a separate border trace.
            fig.add_trace(go.Scatter3d(
                x=np.append(contour_x, contour_x[0]),
                y=np.append(contour_y, contour_y[0]),
                z=np.append(contour_z, contour_z[0]),
                mode='lines',
                line=dict(color='black', width=5),
                showlegend=False
            ))
        
        # Find contours at the upper z limit.
        contours_upper = find_contours(Z, level=ax_zmax)
        for contour in contours_upper:
            contour_x = np.interp(contour[:, 1], [0, len(X)-1], [X[0], X[-1]])
            contour_y = np.interp(contour[:, 0], [0, len(Y)-1], [Y[0], Y[-1]])
            contour_z = np.full_like(contour_x, ax_zmax)
            fig.add_trace(go.Scatter3d(
                x=np.append(contour_x, contour_x[0]),
                y=np.append(contour_y, contour_y[0]),
                z=np.append(contour_z, contour_z[0]),
                mode='lines',
                line=dict(color='black', width=5),
                showlegend=False
            ))

    fig.add_trace(go.Scatter3d(
    x=[fp_points[:,2][0]],
    y=[fp_points[:,2][1]],
    z=[fp_points[:,2][2]],
    mode='markers',
    marker=dict(
        symbol='circle',
        size=20,
        color='green',  # half transparent green fill
        line=dict(color='green', width=2)  # solid green border
    ),
    name="Saddle Points"
))
# ============================
# 4. Update Layout & Camera Settings
# ============================
fig.update_layout(
    title=dict(text="Decision-Making 3D Visualization", font=dict(size=24)),
    scene=dict(
        xaxis=dict(title='X', range=[0.35, 0.85], backgroundcolor='rgb(230,230,230)', gridcolor='white'),
        yaxis=dict(title='Y', range=[0.35, 0.85], backgroundcolor='rgb(230,230,230)', gridcolor='white'),
        zaxis=dict(title='Z', range=[0.3, 0.7], backgroundcolor='rgb(230,230,230)', gridcolor='white'),
        aspectmode='cube',
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.2)
        )
    ),
    margin=dict(l=0, r=0, b=0, t=50)
)

# ===========
# ============================
# 5. Save and Show Plot
# ============================
#fig.write_image("Decision-making.png", scale=2)
#fig.write_image("Decision-making.svg")

fig.show()  
#import plotly.io as pio  # should already be imported at top
#pio.write_image(fig, "Decision-making.svg") 