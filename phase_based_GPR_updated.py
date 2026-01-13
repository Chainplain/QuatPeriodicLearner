import numpy as np
from scipy.optimize import minimize

def similarity_defined_by_chainplain(phase, cluster_centers):
    if isinstance(phase, (int, float)):
        phase = np.array([phase])
    if isinstance(cluster_centers, (int, float)):
        cluster_centers = np.array([cluster_centers])
    similarity = 1 - np.cos((phase - cluster_centers) / 2.0)
    return similarity

def phase_kmeans_optimization(phase, n_clusters):
    
    
    # Initialize the cluster centers randomly on the unit sphere
    np.random.seed(58)
    cluster_centers = np.random.uniform(0, 2 * np.pi, n_clusters)

    def objective_function(cluster_centers, phase, n_clusters):
        
        
        similarity = np.zeros( (len(phase), n_clusters) )
        
        for i in range(len(phase)):
            for j in range(n_clusters):
                similarity[i, j] = similarity_defined_by_chainplain(phase[i], cluster_centers[j])
        
        # Assign each point to the nearest cluster center
        labels = np.argmin(similarity, axis=1)
        
        # Calculate the cost (sum of squared cosine distances)
        cost = 0
        for i in range(n_clusters):
            cost += np.sum(similarity[labels == i, i]  ** 2)  # Squared cosine distance
        
        return cost
        
        # Calculate cosine similarities between data points and cluster centers
        similarity = cosine_similarity(X, cluster_centers)
        
        # Assign each point to the nearest cluster center
        labels = np.argmax(similarity, axis=1)
        
        # Calculate the cost (sum of squared cosine distances)
        cost = 0
        for i in range(n_clusters):
            cost += np.sum((similarity[labels == i, i] - 1) ** 2)  # Squared cosine distance
        
        return cost
    
    # for iteration in range(max_iter):
        # Optimize cluster centers using scipy's minimize function
    result = minimize(objective_function, cluster_centers, args=(phase, n_clusters),
                        method='L-BFGS-B', options={'disp': False, 'maxiter': 10})
    
    
    new_cluster_centers = result.x

    
    # Compute the cosine similarity again for cluster assignments
    similarity = np.zeros( (len(phase), len(new_cluster_centers)) )
    
    for i in range(len(phase)):
        for j in range(len(new_cluster_centers)):
            similarity[i, j] = similarity_defined_by_chainplain(phase[i], new_cluster_centers[j])
            
    labels = np.argmin(similarity, axis=1)
    
    # Check for convergence (if the change in cluster centers is small)
    # if np.linalg.norm(cluster_centers - new_cluster_centers) < tol:
    #     print(f"Converged at iteration {iteration}")
    #     break
    
    cluster_centers = new_cluster_centers
    
    return cluster_centers, labels

def phase_kmeans_fast(phase, cluster_num, cluster_centers = None, max_iter=100, tol=1e-4):
    # Randomly initialize cluster centers (use phase values as initial centers)
    if cluster_centers is None:
        cluster_centers = np.random.choice(phase, cluster_num, replace=False)
    
    for iteration in range(max_iter):
        # Compute similarity between points and cluster centers
        similarity = similarity_defined_by_chainplain(phase[:, None] , cluster_centers)
        
        # Assign each point to the cluster with the highest similarity
        labels = np.argmin(similarity, axis=1)
        
        # Compute new cluster centers based on the mean phase value of points assigned to each cluster
        new_cluster_centers = np.array([np.mean(phase[labels == i]) for i in range(cluster_num)])
        
        # Check for convergence (if cluster centers do not change significantly)
        if np.all(np.abs(new_cluster_centers - cluster_centers) < tol):
            break
        
        cluster_centers = new_cluster_centers
    
    return cluster_centers, labels

class Phase_based_GPR:
    """
    Generalized phase-based Gaussian Process Regression.

    - Does not depend on Phase_based_data.
    - Stores data as (time, phase, vector) tuples.
    - The data vector can be arbitrary dimensional (D features).
    """

    def __init__(self, fourier_kernel_trunc_order: int = 6):
        # Each element in pdata_list / buffer is a dict:
        # {"time": float, "phase": float, "y": np.ndarray(shape=(D,))}
        self.pdata_list = []
        self.pdata_buffer_list = []

        self.kernel_data_list = []  # list of dicts like pdata but clustered/averaged
        self.Fourier_kernel_trunc_order = fourier_kernel_trunc_order
        self.periodic_GPR_variance = 1e-3

        self.is_preparing_estimation = False
        self.cluster_centers = None
        self.labels = None

        self.is_first_time_K_means = True

    # ------------------------------------------------------------------
    # Data management
    # ------------------------------------------------------------------
    def push_data(self, time_record, phase, y_vector):
        """
        Append a single observation.

        Parameters
        ----------
        time_record : float
        phase       : float (radians)
        y_vector    : array-like, shape (D,)
        """
        y_vec = np.asarray(y_vector, dtype=float).ravel()
        self.pdata_buffer_list.append(
            {
                "time": float(time_record),
                "phase": float(phase),
                "y": y_vec,
                "y_osc": np.full_like(y_vec, np.nan, dtype=float),
            }
        )

    def flush_buffer(self):
        """Move all buffered data to the main list, validating y-vector dimensionality."""
        if not self.pdata_buffer_list:
            return

        # Determine reference dimension
        if self.pdata_list:
            ref_dim = int(self.pdata_list[0]["y"].ravel().shape[0])
        else:
            # if main list empty, use first buffered sample as reference
            ref_dim = int(np.asarray(self.pdata_buffer_list[0]["y"]).ravel().shape[0])

        # Validate and normalize buffered entries
        for idx, pdata in enumerate(self.pdata_buffer_list):
            y_vec = np.asarray(pdata["y"]).ravel()
            if y_vec.shape[0] != ref_dim:
                raise ValueError(
                    f"Buffered sample at index {idx} has dimension {y_vec.shape[0]}, "
                    f"expected {ref_dim} to match existing data."
                )
            pdata["y"] = y_vec


            # Ensure y_osc exists and matches dimensionality
            if "y_osc" not in pdata or pdata["y_osc"] is None:
                pdata["y_osc"] = np.full(ref_dim, np.nan, dtype=float)
            else:
                y_osc_vec = np.asarray(pdata["y_osc"], dtype=float).ravel()
                if y_osc_vec.shape[0] != ref_dim:
                    raise ValueError(
                        f"Buffered sample at index {idx} has y_osc dimension {y_osc_vec.shape[0]}, "
                        f"expected {ref_dim} to match existing data."
                    )
                pdata["y_osc"] = y_osc_vec
        # All checks passed; move buffer to main list
        self.pdata_list.extend(self.pdata_buffer_list)
        self.pdata_buffer_list = []

    def only_keep_data_by_cycle(self, cycle_num: int):
        """
        Keep only the latest `cycle_num` cycles, walking backward in phase.

        This logic is unchanged, but works on the `phase` field of dicts.
        """
        self.flush_buffer()
        if not self.pdata_list:
            return

        is_rewind_into_a_new_cycle = False
        i_erase_prev = len(self.pdata_list) - 1
        cycle_count = 0
        last_phase = self.pdata_list[-1]["phase"]

        for i_pdata in range(len(self.pdata_list) - 1, 0, -1):
            cur_phase = self.pdata_list[i_pdata]["phase"]
            sin_diff = np.sin(cur_phase - last_phase)
            cos_diff = np.cos(cur_phase - last_phase)

            # Quadrant 4
            if sin_diff <= 0 and cos_diff >= 0 and is_rewind_into_a_new_cycle:
                cycle_count += 1
                if cycle_count == cycle_num:
                    i_erase_prev = i_pdata
                    break
                is_rewind_into_a_new_cycle = False

            # Quadrant 2
            if sin_diff >= 0 and cos_diff <= 0 and not is_rewind_into_a_new_cycle:
                is_rewind_into_a_new_cycle = True

        self.pdata_list = self.pdata_list[i_erase_prev:]

    def only_keep_data_by_count(self, data_num: int):
        """Keep only the latest `data_num` samples."""
        self.flush_buffer()
        if len(self.pdata_list) > data_num:
            self.pdata_list = self.pdata_list[-data_num:]

    
    def compute_y_osc(self):
        """
        Compute per-sample oscillatory component `y_osc` from `y`.

        For each sample index i, let N be the number of samples in the cycle that
        sample i belongs to (cycle boundaries inferred from phase wrap-around).
        Define a centered window of length N around i. If the full window is
        available, then for each output dimension d:

            y_osc[i, d] = y[i, d] - mean(y[left:right, d])

        Samples near the beginning/end that do not have a full half-cycle of
        context remain as NaN vectors.
        """
        if not self.pdata_list:
            return

        phases = np.asarray([p["phase"] for p in self.pdata_list], dtype=float)
        Y = np.stack([np.asarray(p["y"], dtype=float).ravel() for p in self.pdata_list], axis=0)
        N_total, D = Y.shape

        # Default: all NaNs
        Y_osc = np.full((N_total, D), np.nan, dtype=float)

        # Infer cycle id by detecting phase wrap-around in time order
        cycle_id = np.zeros(N_total, dtype=int)
        cur_cycle = 0
        for i in range(1, N_total):
            dphi = phases[i] - phases[i - 1]
            # If phase jumps backwards by ~2π, we've started a new cycle.
            if dphi < -np.pi:
                cur_cycle += 1
            cycle_id[i] = cur_cycle

        # Cycle length lookup
        unique_ids, counts = np.unique(cycle_id, return_counts=True)
        cycle_len = {int(cid): int(cnt) for cid, cnt in zip(unique_ids, counts)}

        # One-cycle moving-average removal, cycle-adaptive window length
        for i in range(N_total):
            Nc = cycle_len[int(cycle_id[i])]
            half_before = Nc // 2
            half_after = Nc - half_before  # ensures window length Nc

            left = i - half_before
            right = i + half_after  # exclusive
            if left < 0 or right > N_total:
                continue

            mean_window = Y[left:right, :].mean(axis=0)
            Y_osc[i, :] = Y[i, :] - mean_window

        # Store back into pdata_list
        for i, pdata in enumerate(self.pdata_list):
            pdata["y_osc"] = Y_osc[i, :]

# ------------------------------------------------------------------
    # K-means-like clustering on phase
    # ------------------------------------------------------------------
    def K_means_average(self, cluster_num: int = 14):
        """
        Cluster by phase and build kernel_data_list as cluster-wise means.

        kernel_data_list entries are dicts with:
        - "phase": mean phase in cluster
        - "y_mean": mean of y over cluster, shape (D,)
        - "y_std" : std of y over cluster, shape (D,)
        """
        # self.compute_y_osc()
        if len(self.pdata_list) < cluster_num:
            return

        phase_data = np.array([p["phase"] for p in self.pdata_list])

        if self.is_first_time_K_means or self.cluster_centers is None:
            self.cluster_centers, self.labels = phase_kmeans_optimization(
                phase_data, cluster_num
            )
            self.is_first_time_K_means = False
        else:
            self.cluster_centers, self.labels = phase_kmeans_fast(
                phase_data, cluster_num, cluster_centers=self.cluster_centers
            )

        # Sort clusters by center
        sorted_indices = np.argsort(self.cluster_centers)
        self.cluster_centers = self.cluster_centers[sorted_indices]
        self.labels = np.array([sorted_indices[label] for label in self.labels])

        len_of_pdata_list = len(self.pdata_list)
        self.kernel_data_list = []

        # Assume all y vectors share same dimension D
        D = self.pdata_list[0]["y"].shape[0]

        for i_cluster in range(cluster_num):
            # indices of samples in this cluster
            idx = [
                i
                for i in range(len_of_pdata_list)
                if self.labels[i] == i_cluster
                and not np.all(
                    np.isnan(
                        self.pdata_list[i].get(
                            "y_osc", np.full(D, np.nan, dtype=float)
                        )
                    )
                )
            ]
            # if not idx:
            #     # Empty cluster: keep previous kernel entry if exists, else skip
            #     if len(self.kernel_data_list) > i_cluster:
            #         self.kernel_data_list.append(self.kernel_data_list[i_cluster])
            #     continue
            if not idx:
                # No valid (non-NaN) y_osc samples in this cluster
                continue

            phases = np.array([self.pdata_list[i]["phase"] for i in idx])
            ys = np.stack([self.pdata_list[i]["y_osc"] for i in idx], axis=0)  # (N_c, D)

            y_mean = ys.mean(axis=0)
            y_std = ys.std(axis=0)

            current_kernel = {
                "time": -1.0,
                "phase": float(phases.mean()),
                "y_mean": y_mean,
                "y_std": y_std,
            }

            self.kernel_data_list.append(current_kernel)

        # Ensure exactly cluster_num entries
        if len(self.kernel_data_list) > cluster_num:
            self.kernel_data_list = self.kernel_data_list[:cluster_num]

    def flush_data_in_buffer_and_remove(self):
        """
        Move buffer to main list and drop the oldest len(buffer) items
        from the front of pdata_list.
        """
        self.pdata_list.extend(self.pdata_buffer_list)
        del self.pdata_list[: len(self.pdata_buffer_list)]

    def intelligently_flush_data_in_buffer(self):
        """
        Insert buffered samples while roughly keeping per-cluster counts stable:
        for each new sample, remove the oldest sample from the closest cluster.
        """
        if self.cluster_centers is None or self.labels is None or not len(
            self.pdata_list
        ):
            self.pdata_list.extend(self.pdata_buffer_list)
            self.pdata_buffer_list = []
            return

        for pdata in self.pdata_buffer_list:
            phase = pdata["phase"]

            # find nearest cluster center in phase
            diffs = np.abs(phase - self.cluster_centers)
            min_index = int(np.argmin(diffs))

            # remove oldest data in that cluster
            for idx in range(len(self.pdata_list)):
                if self.labels[idx] == min_index:
                    del self.pdata_list[idx]
                    self.labels = np.delete(self.labels, idx)
                    break

            # append new sample (label not updated here; recompute when re-clustering)
            self.pdata_list.append(pdata)

        self.pdata_buffer_list = []

    # ------------------------------------------------------------------
    # Kernel
    # ------------------------------------------------------------------
    def Fourier_kernel(self, phi_a: float, phi_b: float) -> float:
        n_terms = self.Fourier_kernel_trunc_order
        fourier_vec_a = np.zeros(2 * n_terms)
        fourier_vec_b = np.zeros(2 * n_terms)

        for i in range(1, n_terms + 1):
            fourier_vec_a[2 * i - 2] = np.sin(i * phi_a)
            fourier_vec_a[2 * i - 1] = np.cos(i * phi_a)

            fourier_vec_b[2 * i - 2] = np.sin(i * phi_b)
            fourier_vec_b[2 * i - 1] = np.cos(i * phi_b)

        fourier_mat_transpose_a = np.asmatrix(fourier_vec_a)
        fourier_mat_transpose_b = np.asmatrix(fourier_vec_b)

        raw_output = 2.0 * fourier_mat_transpose_a @ fourier_mat_transpose_b.T
        return float(raw_output[0, 0])

    # ------------------------------------------------------------------
    # Prepare matrices for GPR
    # ------------------------------------------------------------------
    def update_estimation_essentials(self):
        """
        Build Gram matrix and target statistics for multi-dimensional outputs.

        For each output dimension d:
        - mean_y[d]: global mean across kernels
        - Y_osc[:, d]: (N, 1) column of mean-subtracted values
        - noise_diag[d]: (N, N) diagonal matrix from y_std[d]
        """
        kernel_num = len(self.kernel_data_list)
        if kernel_num == 0:
            self.is_preparing_estimation = False
            return

        # print('kernel_num:', kernel_num)
        # Gram matrix
        self.K_Gram = np.zeros((kernel_num, kernel_num))
        for i in range(kernel_num):
            for j in range(kernel_num):
                self.K_Gram[i, j] = self.Fourier_kernel(
                    self.kernel_data_list[i]["phase"],
                    self.kernel_data_list[j]["phase"],
                )

        # Collect y_mean and y_std into arrays of shape (kernel_num, D)
        Y_means = np.stack(
            [k["y_mean"] for k in self.kernel_data_list], axis=0
        )  # (N, D)
        Y_stds = np.stack([k["y_std"] for k in self.kernel_data_list], axis=0)  # (N, D)
        self.D = Y_means.shape[1]
        # print("D:", self.D)

        # Global mean per dimension
        self.mean_y = Y_means.mean(axis=0)  # (D,)

        # Oscillatory components as matrices (N, 1) per dimension
        self.Y_osc_list = []  # list of (N,1) matrices, one per dimension
        self.noise_diag_list = []  # list of (N,N) diagonal matrices, per dimension

        for d in range(self.D):
            y_d = Y_means[:, d]  # (N,)
            std_d = Y_stds[:, d]  # (N,)

            Y_osc_d = np.asmatrix(y_d - self.mean_y[d]).T  # (N,1)
            # print('Y_osc_d:', Y_osc_d)
            
            self.Y_osc_list.append(Y_osc_d)

            # noise variance: use std^2; if std is zero, add small epsilon
            var_d = std_d ** 2
            # var_d[var_d == 0.0] = self.periodic_GPR_variance
            noise_diag_d = np.diag(var_d)
            self.noise_diag_list.append(noise_diag_d)
        # print('noise_diag_list:', self.noise_diag_list)
        self.is_preparing_estimation = True

    # ------------------------------------------------------------------
    # GPR prediction
    # ------------------------------------------------------------------
    def return_gpr_estimate_osc(self, phase: float):
        """
        Predict mean and variance for arbitrary-dimensional output at given phase.

        Returns
        -------
        f_osc_est : np.ndarray, shape (D,)
            Posterior mean of each oscillation output dimension.
        var_est : np.ndarray, shape (D,)
            Posterior variance of each output dimension.
        """
        if not self.is_preparing_estimation:
            raise RuntimeError("Call update_estimation_essentials() before prediction.")

        kernel_num = len(self.kernel_data_list)
        K_periodic_vec = np.zeros(kernel_num)
        for i in range(kernel_num):
            K_periodic_vec[i] = self.Fourier_kernel(
                phase, self.kernel_data_list[i]["phase"]
            )

        K_vec = np.asmatrix(K_periodic_vec).T  # (N,1)
        k_self = self.Fourier_kernel(phase, phase)

        f_osc_est = np.zeros(self.D)
        var_est = np.zeros(self.D)

        # Shared inverse is not possible because noise_diag differs per dimension
        for d in range(self.D):
            A = self.K_Gram + self.noise_diag_list[d]
            A_inv = np.linalg.inv(A)

            f_d = K_vec.T @ A_inv @ self.Y_osc_list[d]
            v_d = k_self - K_vec.T @ A_inv @ K_vec

            f_osc_est[d] = float(f_d[0, 0])
            var_est[d] = float(v_d[0, 0])

        return f_osc_est, var_est
