import scipy.io as io
import numpy as np
import scipy.sparse as spa
import scipy.sparse.linalg as spla
import os 

# FEM
def solve_Poisson_FEM(kappa, BC, f, N_sub: int = None):
    """
    Enhanced Q1 FEM solver for high-contrast cell-centered kappa using nodal arrays.

    Parameters
    ----------
    kappa : ndarray of shape (Nx, Ny)
        Element-wise (cell-centered) constant diffusion coefficient.
    BC : ndarray of shape (Nx + 1, Ny + 1)
        Dirichlet boundary values evaluated at grid nodes (only boundary entries are read).
    f : ndarray of shape (Nx + 1, Ny + 1)
        Right-hand side source values evaluated at grid nodes.
    N_sub : int, optional
        Number of subdomains per axis (for N_sub x N_sub decomposition).
        If provided (and Nx, Ny are divisible by N_sub), also returns exact
        subdomain-wise one-sided gradients without smearing across interfaces.

    Returns
    -------
    u : ndarray of shape (Nx + 1, Ny + 1)
        Nodal FEM solution.
    grad_u_sub : ndarray of shape (N_sub, N_sub, nx_sub + 1, ny_sub + 1, 2) or None
        One-sided nodal gradient (du/dx, du/dy) per subdomain (if N_sub is given).
    """
    Nx, Ny = kappa.shape
    assert BC.shape == (Nx + 1, Ny + 1), f"Expected BC shape {(Nx + 1, Ny + 1)}, got {BC.shape}"
    assert f.shape == (Nx + 1, Ny + 1), f"Expected f shape {(Nx + 1, Ny + 1)}, got {f.shape}"

    dx, dy = 1.0 / Nx, 1.0 / Ny

    # 1. Closed-form reference stiffness (K_ref) and mass (M_ref) matrices for Q1 rectangle
    rx, ry = dy / dx, dx / dy
    K_ref = (rx / 6.0) * np.array([
        [ 2, -2, -1,  1],
        [-2,  2,  1, -1],
        [-1,  1,  2, -2],
        [ 1, -1, -2,  2]
    ], dtype=np.float64) + (ry / 6.0) * np.array([
        [ 2,  1, -1, -2],
        [ 1,  2, -2, -1],
        [-1, -2,  2,  1],
        [-2, -1,  1,  2]
    ], dtype=np.float64)

    M_ref = (dx * dy / 36.0) * np.array([
        [4, 2, 1, 2],
        [2, 4, 2, 1],
        [1, 2, 4, 2],
        [2, 1, 2, 4],
    ], dtype=np.float64)

    # 2. Element connectivity, stiffness, and load vectors
    node_ids = np.arange((Nx + 1) * (Ny + 1)).reshape((Nx + 1, Ny + 1))
    elem_nodes = np.column_stack([
        node_ids[:-1, :-1].ravel(),  # bottom-left
        node_ids[1:, :-1].ravel(),   # bottom-right
        node_ids[1:, 1:].ravel(),    # top-right
        node_ids[:-1, 1:].ravel(),   # top-left
    ])  # shape (Nx*Ny, 4)

    Ke = kappa.ravel()[:, None, None] * K_ref[None, :, :]  # (Nx*Ny, 4, 4)
    Fe = f.ravel()[elem_nodes] @ M_ref.T                   # (Nx*Ny, 4)

    # 3. Direct interior-only DOF numbering & BC application
    b_mask = np.zeros((Nx + 1, Ny + 1), dtype=bool)
    b_mask[0, :] = b_mask[-1, :] = b_mask[:, 0] = b_mask[:, -1] = True

    u = np.zeros((Nx + 1, Ny + 1), dtype=np.float64)
    u[b_mask] = BC[b_mask]
    u_flat = u.ravel()

    int_map = np.full((Nx + 1) * (Ny + 1), -1, dtype=np.int64)
    int_map[~b_mask.ravel()] = np.arange(np.sum(~b_mask))
    n_int = int(np.sum(~b_mask))

    # Subtract Dirichlet BC contribution at the element level before assembly
    Fe -= np.einsum('eij,ej->ei', Ke, u_flat[elem_nodes])

    elem_int = int_map[elem_nodes]  # (Nx*Ny, 4)
    rows = np.repeat(elem_int, 4, axis=1).ravel()
    cols = np.tile(elem_int, (1, 4)).ravel()
    vals = Ke.ravel()

    valid = (rows >= 0) & (cols >= 0)
    A_int = spa.coo_matrix((vals[valid], (rows[valid], cols[valid])), shape=(n_int, n_int)).tocsc()

    b_rows = elem_int.ravel()
    b_vals = Fe.ravel()
    b_valid = b_rows >= 0
    b_int = np.bincount(b_rows[b_valid], weights=b_vals[b_valid], minlength=n_int)

    # 4. Solve interior linear system
    u_flat[~b_mask.ravel()] = spla.spsolve(A_int, b_int)
    u = u_flat.reshape((Nx + 1, Ny + 1))

    # 5. Optional: One-sided subdomain nodal gradients (for H1 error without kink smearing)
    grad_u_sub = None
    if N_sub is not None:
        assert Nx % N_sub == 0 and Ny % N_sub == 0, "Nx and Ny must be divisible by N_sub."
        nx_s, ny_s = Nx // N_sub, Ny // N_sub
        grad_u_sub = np.zeros((N_sub, N_sub, nx_s + 1, ny_s + 1, 2), dtype=np.float64)

        dN_dx_corners = (1.0 / dx) * np.array([
            [-1.0,  1.0,  0.0,  0.0],  # corner (0,0)
            [-1.0,  1.0,  0.0,  0.0],  # corner (1,0)
            [ 0.0,  0.0,  1.0, -1.0],  # corner (1,1)
            [ 0.0,  0.0,  1.0, -1.0],  # corner (0,1)
        ], dtype=np.float64)
        dN_dy_corners = (1.0 / dy) * np.array([
            [-1.0,  0.0,  0.0,  1.0],  # corner (0,0)
            [ 0.0, -1.0,  1.0,  0.0],  # corner (1,0)
            [ 0.0, -1.0,  1.0,  0.0],  # corner (1,1)
            [-1.0,  0.0,  0.0,  1.0],  # corner (0,1)
        ], dtype=np.float64)

        for idx in range(N_sub):
            for jdx in range(N_sub):
                u_loc = u[idx * nx_s : (idx + 1) * nx_s + 1, jdx * ny_s : (jdx + 1) * ny_s + 1]
                u_e = np.stack([
                    u_loc[:-1, :-1],
                    u_loc[1:, :-1],
                    u_loc[1:, 1:],
                    u_loc[:-1, 1:],
                ], axis=-1)

                gx_e = np.einsum('ijm,cm->ijc', u_e, dN_dx_corners)
                gy_e = np.einsum('ijm,cm->ijc', u_e, dN_dy_corners)

                gx_sum = np.zeros((nx_s + 1, ny_s + 1), dtype=np.float64)
                gy_sum = np.zeros((nx_s + 1, ny_s + 1), dtype=np.float64)
                counts = np.zeros((nx_s + 1, ny_s + 1), dtype=np.float64)

                offsets = [(0, 0), (1, 0), (1, 1), (0, 1)]
                for c, (ox, oy) in enumerate(offsets):
                    gx_sum[ox : ox + nx_s, oy : oy + ny_s] += gx_e[:, :, c]
                    gy_sum[ox : ox + nx_s, oy : oy + ny_s] += gy_e[:, :, c]
                    counts[ox : ox + nx_s, oy : oy + ny_s] += 1.0

                grad_u_sub[idx, jdx, :, :, 0] = gx_sum / counts
                grad_u_sub[idx, jdx, :, :, 1] = gy_sum / counts

    return u, grad_u_sub

def main():
    # Directories and hyperparams
    l = 16
    l2 = 1
    scale = 10**4 # > 1
    smooth = True
    harmonic = False
    k = 8
    
    Nx, Ny = 1920, 1920
    tx, ty = int(Nx/l), int(Ny/l)
    xmin, xmax = 0, 1
    ymin, ymax = 0, 1
    BC = np.zeros((2*Nx+2*Ny+1,))
    bc_fn = np.zeros((Nx+1,Ny+1)) # masked only at boundary
    x = np.linspace(xmin, xmax, Nx+1)
    y = np.linspace(ymin, ymax, Ny+1)
    xx, yy = np.meshgrid(x,y,indexing='ij')
    f = 2*(np.pi*l2)**2 * np.sin(np.pi*l2*xx)*np.sin(np.pi*l2*yy)
    xk = np.linspace(xmin+1/(2*Nx), xmax-1/(2*Nx), Nx)
    yk = np.linspace(xmin+1/(2*Ny), xmax-1/(2*Ny), Ny)
    xxk, yyk = np.meshgrid(xk,yk,indexing='ij')
    
    os.makedirs('train_sol_data', exist_ok=True)
    if smooth:
        data_name = 'train_sol_data/hetero_region_'+str(l)+'_sin_'+str(l2)+'_'+str(Nx+1)+'_smooth' 
        if k > 0:
            g_center = (np.tanh(k*np.sin(np.pi*l*xxk))*np.tanh(k*np.sin(np.pi*l*yyk)))/np.tanh(k)
            g_grid = (np.tanh(k*np.sin(np.pi*l*xx))*np.tanh(k*np.sin(np.pi*l*yy)))/np.tanh(k)
        else: 
            g_center = np.sin(np.pi*l*xxk)*np.sin(np.pi*l*yyk)
            g_grid = np.sin(np.pi*l*xx)*np.sin(np.pi*l*yy)
        if harmonic:
            data_name = data_name + '_harmonic_' + str(int(k))
            kappa = 2*scale / ((scale+1) + (scale-1)*g_center)
            kappa_grid = 2*scale / ((scale+1) + (scale-1)*g_grid)
        else: # Geometric
            kappa = scale**(.5 - .5*g_center)
            kappa_grid = scale**(.5 - .5*g_grid)
        
        if scale > 1:
            sol, sol_grad_sub = solve_Poisson_FEM(kappa, bc_fn, f, l)
        else: # Exact solution known for scale = 1
            sol = np.sin(np.pi*l2*xx)*np.sin(np.pi*l2*yy)
        kgrad_x, kgrad_y = np.gradient(kappa_grid,x,y,edge_order=2)
        kappa_grad = np.stack((kgrad_x, kgrad_y),axis=-1)
            
        mdic = {"sol": sol, "sol_grad_sub": sol_grad_sub, "kappa": kappa_grid, "kappa_grad": kappa_grad}

        io.savemat(data_name+'.mat',mdic)
        
        np.save(data_name+'_sol.npy', sol)
        np.save(data_name+'_grad_sub.npy', sol_grad_sub)
        np.save(data_name+'_kappa.npy', kappa_grid)
        np.save(data_name+'_kappa_grad.npy', kappa_grad)

    else:
        data_name = 'hetero_region_'+str(l)+'_sin_'+str(l2)+'_'+str(Nx+1)
        kappa = np.ones((Nx,Ny))
        black_tile = scale * np.ones((tx,ty))
        for i in range(l):
            for j in range(l):
                if (i+j) % 2 == 1:
                    kappa[tx*i:tx*(i+1),ty*j:ty*(j+1)] = black_tile
        
        sol, sol_grad_sub = solve_Poisson_FEM(kappa, bc_fn, f, l)
            
        mdic = {"sol": sol, "sol_grad_sub": sol_grad_sub, "kappa": kappa}
        io.savemat(data_name+'.mat',mdic)
        
        np.save(data_name+'_sol.npy', sol)
        np.save(data_name+'_grad_sub.npy', sol_grad_sub)
        np.save(data_name+'_kappa.npy', kappa)
    
if __name__ == '__main__':    
    main()