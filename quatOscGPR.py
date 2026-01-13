import matplotlib.pyplot as plt
import math
import signal
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splrep, splev
from scipy.optimize import minimize
from scipy.signal import correlate
from sympy import Quaternion
from scipy.signal import butter



from phase_based_GPR_updated import Phase_based_GPR
# write package versions to requirements.txt
# try:
#     from importlib.metadata import version, PackageNotFoundError  # Python 3.8+
# except Exception:
#     try:
#         def version(pkg):
#             return _get_dist(pkg).version
#     except Exception:
#         def version(pkg):
#             raise PackageNotFoundError

# pkgs = [
#     "matplotlib",
#     "pandas",
#     "numpy",
#     "scipy",
#     "sympy",
# ]

# lines = []
# for pkg in pkgs:
#     try:
#         ver = version(pkg)
#     except Exception:
#         try:
#             m = import_module(pkg)
#             ver = getattr(m, "__version__", "unknown")
#         except Exception:
#             ver = "not-installed"
#     lines.append(f"{pkg}=={ver}")

# # local / project module
# try:
#     ver = getattr(local_mod, "__version__", "local")
# except Exception:
#     ver = "local"
# lines.append(f"phase_based_GPR_updated=={ver}")

# with open("requirements.txt", "w", encoding="utf-8") as fh:
#     fh.write("\n".join(lines) + "\n")

# print("requirements.txt written with the following entries:")
# print("\n".join(lines))



class freq_est_data:
    time_4_freq : float
    freq_mean_4_freq : float
    freq_ob_noise_4_freq : float

def design_butterworth_filter(cutoff, fs, order=2):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

# Online filter class with timestamp support
class OnlineButterworthFilter:
    def __init__(self, b, a, initial_value=0.0):
        self.b = np.array(b, dtype=float)  # Numerator coefficients
        self.a = np.array(a, dtype=float)  # Denominator coefficients

        # Histories
        self.x = np.zeros(len(self.b))          # Input history
        self.y = np.zeros(len(self.a) - 1)      # Output history

        self.last_time = None  # Track the last timestamp

        # Optional initial output value
        self.initialized = False
        self.initial_value = float(initial_value)

    def _apply_initial_value(self, value):
        # Set the internal state so that the filter output starts at `value`
        # Assume steady-state constant input == output
        self.x[:] = value
        self.y[:] = value
        self.initialized = True

    def set_initial_value(self, value):
        """Public method to (re)initialize the filter state."""
        self.initial_value = float(value)
        # If already running, immediately apply
        self._apply_initial_value(self.initial_value)

    def process_sample(self, sample, timestamp):
        # Handle the first sample (initialize last_time and state)
        if self.last_time is None:
            self.last_time = timestamp
        if not self.initialized:
            self._apply_initial_value(self.initial_value)

        # Compute the time difference (delta_t) since the last sample
        delta_t = timestamp - self.last_time
        self.last_time = timestamp

        # Shift input history
        self.x = np.roll(self.x, 1)
        self.x[0] = sample

        # Compute the output using the difference equation
        y_new = (np.dot(self.b, self.x) - np.dot(self.a[1:], self.y)) / self.a[0]

        # Shift output history
        self.y = np.roll(self.y, 1)
        self.y[0] = y_new

        return y_new

class Freq_estimator:
    # No more overlap here.
    def __init__(self):
        self.phase = 0
        self.interp_freq = 256.0 # Hz, interpolation frequency
        self.window_width = 512
        self.time_length_2_fft = self.window_width / self.interp_freq
        self.unacceptable_time_delay = 5.0 # seconds
        
        self.last_fft_time = 0.0
        
        self.time_list =  []
        self.acc_z_list = []
        self.agv_y_list = []
        
        self.interp_kernel_number = 2
        
        self.data_list = []
        
        fs = 50.0  # Sampling frequency (Hz)
        cutoff = 0.25 # Cutoff frequency (Hz)

        # Design the filter
        b, a = design_butterworth_filter(cutoff, fs)
        self.freq_online_filter = OnlineButterworthFilter(b, a)
        
        self.start_freq     = 1.0
        self.end_freq       = 8.0
        
        self.ignore_mag_norm = 0.2
        
        # self. f_gpr_est = Freq_GPR_estimator(sigma_k_up2 = 1e1, 
        #                                      l_freq = 1e1, 
        #                                      unacceptable_time_delay = self.time_length_2_fft * 2)
    
    def radix2_fft(self, x):
        N = len(x)
        if N <= 1:
            return x
        even = self.radix2_fft(x[0::2])
        odd  = self.radix2_fft(x[1::2])
        twiddle = np.exp(-2j * np.pi * np.arange(N // 2) / N)
        return np.concatenate([even + twiddle * odd, even - twiddle * odd])
    
    def fftfreq_manual(self, n, d):
        # Generate an array of indices [0, 1, 2, ..., n-1]
        result = np.arange(n) / (n * d)
        
        # Shift negative frequencies to the second half of the result array
        result[:n//2] = result[:n//2]
        result[n//2:] = result[n//2:] - 1 / d
        
        return result

    def push_data(self, time_l, acc_z_l, agv_y_l):
        
        
        if isinstance(time_l, float):
            self.time_list.append(time_l)
        elif isinstance(time_l, list):
            self.time_list += time_l
        else:
            raise ValueError("time_l should be float or list")
        
        if isinstance(acc_z_l, float):
            self.acc_z_list.append(acc_z_l)
        elif isinstance(acc_z_l, list):
            self.acc_z_list += acc_z_l
        else:
            raise ValueError("acc_z_l should be float or list")
        
        if isinstance(agv_y_l, float):
            self.agv_y_list.append(agv_y_l)
        elif isinstance(agv_y_l, list):
            self.agv_y_list += agv_y_l
        else:
            raise ValueError("agv_y_l should be float or list")
        
        
        if len(self.time_list) > 0:
            
            while (self.time_list[-1] - self.time_list[0]) > self.time_length_2_fft:
                end_index = 0
                while (self.time_list[end_index] - self.time_list[0]) <= self.time_length_2_fft:
                    end_index += 1
                    
                new_time = np.linspace(self.time_list[0], self.time_list[end_index], num= self.window_width )

                # print(f"End index: {end_index}")

                interp_acc_z = interp1d(self.time_list[0:end_index + 1], self.acc_z_list[0:end_index + 1], kind='linear')(new_time)
                interp_agv_y = interp1d(self.time_list[0:end_index + 1], self.agv_y_list[0:end_index + 1], kind='linear')(new_time)
                
                # time_axis = np.arange(0, len(new_time) - self.window_width, overlap) / self.window_widths
                
                N = self.window_width
                next_power_of_2 = 2 ** np.ceil(np.log2(N)).astype(int)
                acc_z_buffer = np.pad(interp_acc_z, (0, next_power_of_2 - N), mode='constant')
                
                acc_z_fft_result_raw = self.radix2_fft(acc_z_buffer)
                # print("acc_z_fft_result_raw: ", acc_z_fft_result_raw)
         
                # time.sleep(100)

                
                acc_z_fft_result = np.abs(acc_z_fft_result_raw[:N//2])
                
                
                N = self.window_width
                agv_y_buffer = np.pad(interp_agv_y, (0, next_power_of_2 - N), mode='constant')
                
                agv_y_fft_result_raw = self.radix2_fft(agv_y_buffer)
                agv_y_fft_result = np.abs(agv_y_fft_result_raw[:N//2])
                
                
                freqs = self.fftfreq_manual(len(agv_y_fft_result_raw), 1/self.interp_freq)[:N//2]
                
                
                
                
                
                
                i_start = next((i for i, f in enumerate(freqs) if f > self.start_freq), None)
                i_end = next((i for i, f in enumerate(freqs[::-1]) if f < self.end_freq), None)
                
                # print("freqs:", freqs)
                # print("Frequency start index:", i_start)
                # print("Frequency end index:", i_end)
                
                # time.sleep(100)
                if i_start is not None and i_end is not None:
                    i_end = len(freqs) - i_end
                    freqs = freqs[i_start: i_end]
                    acc_z_fft_result = acc_z_fft_result[i_start: i_end]
                    agv_y_fft_result = agv_y_fft_result[i_start: i_end]
                
                acc_z_fft_result = acc_z_fft_result / np.max(acc_z_fft_result)
                acc_z_fft_result[acc_z_fft_result < self.ignore_mag_norm] = 1e-2    
                agv_y_fft_result = agv_y_fft_result / np.max(agv_y_fft_result)
                agv_y_fft_result[agv_y_fft_result < self.ignore_mag_norm] = 1e-2
      
                freq_mag_sum_acc_z = np.sum(acc_z_fft_result)
                freq_mag_sum_agv_y = np.sum(agv_y_fft_result)
                
                freq_mean_acc_z = np.sum(freqs * acc_z_fft_result) / freq_mag_sum_acc_z
                freq_mean_agv_y = np.sum(freqs * agv_y_fft_result) / freq_mag_sum_agv_y
                
                freq_var_acc_z = np.sum((freqs - freq_mean_acc_z)**2 * acc_z_fft_result) / freq_mag_sum_acc_z
                freq_var_agv_y = np.sum((freqs - freq_mean_agv_y)**2 * agv_y_fft_result) / freq_mag_sum_agv_y
                
                freq_mean_est = (freq_mean_acc_z * freq_var_acc_z + freq_mean_agv_y * freq_var_agv_y) / (freq_var_acc_z + freq_var_agv_y)
                freq_var_est = (freq_var_acc_z * freq_var_acc_z + freq_var_agv_y * freq_var_agv_y) / (freq_var_acc_z + freq_var_agv_y)
                freq_time_est = (self.time_list[end_index] + self.time_list[0]) / 2
                
                # print(f"Frequency Mean Est: {freq_mean_est:.4f} Hz")
                # print(f"Frequency Var Est: {freq_var_est:.4f} Hz^2")
                                
                
                instance = freq_est_data()
                instance.time_4_freq = freq_time_est
                instance.freq_mean_4_freq = freq_mean_est
                instance.freq_ob_noise_4_freq = freq_var_est
                
            
                
                self.data_list.append(instance)
                while len(self.data_list) > self.interp_kernel_number:
                    del self.data_list[0]
                        
                
                # Clear the lists after processing
                del self.time_list[0:end_index]
                del self.acc_z_list[0:end_index]
                del self.agv_y_list[0:end_index]
                
                if len(self.data_list) >= self.interp_kernel_number:
                    time_np_array = np.array([instance.time_4_freq for instance in self.data_list])
                    freq_mean_np_array = np.array([instance.freq_mean_4_freq for instance in self.data_list])
                    freq_var_np_array = np.array([instance.freq_ob_noise_4_freq for instance in self.data_list])
            
                    
                    
                    self.mean_interpolator = splrep(time_np_array, freq_mean_np_array, k=1)
                    self.var_interpolator = splrep(time_np_array, freq_var_np_array, k=1)
   

                 
    
    def return_estimate_from_interp(self, time_current):
        if not self.data_list:
            return None, None  
        
        t_ealiest = self.data_list[ 0].time_4_freq
        t_lattest = self.data_list[-1].time_4_freq
        
        if t_ealiest - time_current > self.unacceptable_time_delay \
            or time_current - t_lattest > self.unacceptable_time_delay:
            return None, None
        
        if len(self.data_list) < self.interp_kernel_number:
            return None, None 
        
       
        
        
        
        freq_mean_est = splev(time_current, self.mean_interpolator )
        freq_var_est  = splev(time_current, self.var_interpolator )
        
        freq_mean_est_filtered =self.freq_online_filter.process_sample(freq_mean_est, time_current)
        
        return freq_mean_est_filtered, freq_var_est


#-------quat things----     
def quaternion_conjugate(q):
    """Compute the conjugate of a quaternion [w, x, y, z]."""
    return [q[0], -q[1], -q[2], -q[3]]

def quaternion_multiply(q1, q2):
    """Multiply two quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return [w, x, y, z]

def relative_rotation(q1, q2):
    """Compute the quaternion representing the rotation from q1 to q2."""
    q1_inv = quaternion_conjugate(q1)
    return quaternion_multiply(q2, q1_inv)
#----------------
def manual_correlate_pure_python(a, v, mode='valid'):
    """
    Computes the discrete, linear correlation of two one-dimensional sequences without using NumPy or SciPy.
    
    Parameters:
    a (list): First input list.
    v (list): Second input list (must be smaller or equal in length to a).
    mode (str): 'valid', 'same', or 'full'.
    
    Returns:
    list: The correlation result.
    """
    if len(v) > len(a):
        a, v = v, a  # Ensure v is the shorter sequence
    
    # Flip v for correlation
    v = v[::-1]

    # Compute full correlation manually
    a_len = len(a)
    v_len = len(v)
    full_len = a_len + v_len - 1
    result = [0] * full_len

    for i in range(full_len):
        for j in range(v_len):
            if 0 <= i - j < a_len:
                result[i] += a[i - j] * v[j]

    if mode == 'valid':
        return result[v_len - 1 : a_len]
    elif mode == 'same':
        start = (full_len - a_len) // 2
        return result[start : start + a_len]
    elif mode == 'full':
        return result
    else:
        raise ValueError("mode must be 'valid', 'same', or 'full'")


def read_file(filepath):
    with open(filepath, 'r') as f:
        return [float(line.strip()) for line in f]

# File paths (adjust if needed)
data_dir = 'c:/工作/Process/QuatPeriodicLearner/data/'
time_data = read_file(data_dir + 'time_imu_0730.txt')
qw = read_file(data_dir + 'qw_0730_list.txt')
qx = read_file(data_dir + 'qx_0730_list.txt')
qy = read_file(data_dir + 'qy_0730_list.txt')
qz = read_file(data_dir + 'qz_0730_list.txt')
acc_z = read_file(data_dir + 'acc_z_0730.txt')

# Compute sampling frequency based on time_data
time_diff = np.diff(time_data)
valid_diff = time_diff[time_diff > 0]
if len(valid_diff) == 0:
    raise ValueError("Unable to compute sampling frequency: non-positive time differences.")
dt = np.median(valid_diff)
sampling_freq = 1.0 / dt
print(f"Estimated sampling frequency: {sampling_freq:.3f} Hz (median dt: {dt:.6f} s)")





freq_estimator = Freq_estimator()

front_cut = 10000
end_cut   = 20000

freq_list = []
freq_est = 4.0

freq_estimator.freq_online_filter.set_initial_value(freq_est)

time_from_start = 0.0
lag_max = 0.0

phase_list = []
phase_cur = 0.0
phase_agv = 0.0

k_phase_lag = 2e-2



is_rewind_into_a_new_cycle = False
cycle_count = 0

global p_GPR_online
p_GPR_online = Phase_based_GPR() 
cycle_number_4_estimate = 5

f_est_list = []
f_est_time_list = []

lag_est_list = []
lag_raw_list = []

lag_max_list = []
lag_time_list = []

qx_before_est_list = []
qy_before_est_list = []
qz_before_est_list = []

import sys
import os
from matplotlib.lines import Line2D
from importlib import import_module
from pkg_resources import get_distribution as _get_dist, DistributionNotFound as PackageNotFoundError
import phase_based_GPR_updated as local_mod
# The following is the main loop for the simulation
##=========================================================
for i_pos in range(front_cut, end_cut):   
    total = end_cut - front_cut
    done = i_pos - front_cut + 1
    total = end_cut - front_cut
    width = 50

    percent = done / total * 100
    filled = int(width * done / total)

    # steady progress bar (single-line)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r[{bar}] {done}/{total} ({percent:6.2f}%)")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")
   
    
        
    time_from_start = time_data[i_pos] - time_data[front_cut]

    freq_estimator.push_data( time_data[i_pos], 
                 acc_z[i_pos], 
                 acc_z[i_pos])
    freq_est_temp, freq_var_temp = \
        freq_estimator.return_estimate_from_interp( time_data[i_pos])
    
    if (not freq_est_temp is  None):
        freq_est = freq_est_temp
    
    freq_list.append(freq_est)  
        
    phase_agv = 2 * np.pi * freq_est
    phase_update1 =  (time_data[i_pos] - time_data[i_pos-1]) * phase_agv 
    phase_update2 = k_phase_lag* 2 * np.pi * (time_data[i_pos] - time_data[i_pos-1]) * lag_max  * freq_est   
    phase_update2 = max(min( phase_update2, phase_update1), -phase_update1)
                  
    phase_cur = phase_cur + phase_update1 + phase_update2
    phase_cur = np.fmod(phase_cur, 2 * np.pi)
    
    phase_list.append(phase_cur)
    
    sin_phase = np.sin(phase_cur)
    cos_phase = np.cos(phase_cur)
    
    
    
    
    # Quadrant 1:
    if sin_phase >= 0 and cos_phase >= 0 and is_rewind_into_a_new_cycle == True:
        cycle_count = cycle_count + 1
        is_rewind_into_a_new_cycle = False
    
    # Quadrant 3: 
    if sin_phase <= 0 and cos_phase <= 0 and is_rewind_into_a_new_cycle == False:
        is_rewind_into_a_new_cycle = True
        
    p_GPR_online.push_data(time_from_start, phase_cur, [qx[i_pos], qy[i_pos], qz[i_pos] , acc_z[i_pos]])
    
    
    update_sampling_length = 5
    if np.mod(i_pos, update_sampling_length)==0 and cycle_count > cycle_number_4_estimate:
        if p_GPR_online.is_preparing_estimation == False:
            p_GPR_online.only_keep_data_by_cycle(cycle_number_4_estimate)
            
        p_GPR_online.flush_data_in_buffer_and_remove()
        p_GPR_online.compute_y_osc()
        p_GPR_online.K_means_average()
        p_GPR_online.update_estimation_essentials()
        
    if p_GPR_online.is_preparing_estimation == True:
        f_est, var_est = p_GPR_online.return_gpr_estimate_osc(phase_cur)
        f_est_list.append(f_est)
        f_est_time_list.append(time_from_start)
        
        qx_before_est_list.append(qx[i_pos])
        qy_before_est_list.append(qy[i_pos])
        qz_before_est_list.append(qz[i_pos])
        
        
        lag_est_list.append(f_est[3])
        lag_raw_list.append(acc_z[i_pos])
        
        phase_corr_check_len = max(40, min(200, int(sampling_freq / (freq_est + 1e-5))))
        
        
        if len(lag_est_list) > phase_corr_check_len:
            signal_est = np.array(lag_est_list[-phase_corr_check_len:])
            signal_raw = np.array(lag_raw_list[-phase_corr_check_len:])
            corr = manual_correlate_pure_python(signal_est, signal_raw, mode='full')
            # corr = correlate(signal_est, signal_raw, mode='full')
            lags = np.arange(-len(signal_est) + 1, len(signal_est))
            lag_max_candidate = lags[np.argmax(corr)]
            
            lag_change_thres = 5
            if len(lag_max_list) > 0 and abs(lag_max_candidate - lag_max_list[-1]) > lag_change_thres:
                lag_max = lag_max_list[-1] + np.sign(lag_max_candidate - lag_max_list[-1]) * lag_change_thres
            else:
                lag_max = lag_max_candidate
            
            # lag_max = 0
            lag_max_list.append(lag_max)
            lag_time_list.append(time_from_start)
        
       

# Plot all components against time in the same figure and save
plt.figure(figsize=(10, 6))
plt.plot(time_data, qw,  label='qw', color='k')
plt.plot(time_data, qx, label='qx', color='r')
plt.plot(time_data, qy, label='qy', color='g')
plt.plot(time_data, qz, label='qz', color='b')
plt.title('Quaternion Components vs Time')
plt.xlabel('Time(Sec)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/quaternion_components_vs_time.svg')
plt.close()
    
    

# Plot the estimated frequency over time and save
plt.figure(figsize=(10, 6))
plt.plot(time_data[front_cut:end_cut], freq_list, label='Estimated Frequency', color='m')
plt.plot(time_data[front_cut:end_cut], phase_list, label='Phase', color='c')
plt.title('Estimated Frequency vs Time')
plt.xlabel('Time (Sec)')
plt.ylabel('Frequency (Hz)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/estimated_frequency_vs_time.svg')
plt.close()



phase_list_p_GPR = [p["phase"] for p in p_GPR_online.pdata_list]
fig, ax = plt.subplots(figsize=(6,6), subplot_kw={'aspect': 'equal'})
print("y_osc in p_GPR_online:")
y_osc_list_p_GPR = [p["y_osc"] for p in p_GPR_online.pdata_list]
for i, y_osc in enumerate(y_osc_list_p_GPR):
    print(f"Index {i}: {y_osc}")


max_labels = max(1, len(set(p_GPR_online.labels)))
for i, phase in enumerate(phase_list_p_GPR):
    color = plt.cm.tab20(float(p_GPR_online.labels[i]) / max_labels)
    ax.plot([0, np.cos(phase)], [0, np.sin(phase)], '-', color=color, zorder=0, lw=2, alpha=0.5)
    y_osc = np.asarray(y_osc_list_p_GPR[i])
    if np.any(np.isnan(y_osc)):
        ax.plot(np.cos(phase), np.sin(phase), 'o', markerfacecolor='black', markeredgecolor='black', markersize=8, markeredgewidth=1)
    else:
        ax.plot(np.cos(phase), np.sin(phase), 'o', markerfacecolor='white', markersize=8, markeredgecolor=color, markeredgewidth=1)

for cluster_center in p_GPR_online.cluster_centers:
    ax.plot(np.cos(cluster_center), np.sin(cluster_center), 'x', color='red', markersize=8, markeredgewidth=2)

# Legend for the three mark types
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markeredgecolor='black', markersize=8, label='Invalid point (NaN y_osc)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markeredgecolor='gray', markersize=8, label='Valid point (has y_osc), colored by label'),
    Line2D([0], [0], marker='x', color='red', markersize=8, label='Cluster center')
]
ax.legend(handles=legend_elements, loc='upper right')


circle = plt.Circle((0, 0), 1, edgecolor='grey', facecolor='none', lw=2)
ax.add_artist(circle)

ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_xticks([])
ax.set_yticks([])

ax.set_title("Phases in p_GPR, colored by label")
plt.savefig('plots/phases_in_p_GPR_colored_by_label.svg')
plt.close()


plt.figure(figsize=(10, 6))

f_est_arr = np.asarray(f_est_list)
t_arr = np.asarray(f_est_time_list)
qx_arr = np.asarray(qx_before_est_list)
qy_arr = np.asarray(qy_before_est_list)
qz_arr = np.asarray(qz_before_est_list)

plt.plot(t_arr, qx_arr - f_est_arr[:, 0], label='qx_smooth',  linewidth=2, color='r', zorder=5)
plt.plot(t_arr, qy_arr - f_est_arr[:, 1], label='qy_smooth', linewidth=2, color='g', zorder=5)
plt.plot(t_arr, qz_arr - f_est_arr[:, 2], label='qz_smooth', linewidth=2, color='b', zorder=5)


lighter_red = '#FFA07A'  # Light Salmon (lighter red)
lighter_green = '#90EE90'  # Light Green
lighter_blue = '#ADD8E6'  # Light Blue

plt.plot(t_arr, qx_arr, label='qx_raw', linewidth=2, color=lighter_red)
plt.plot(t_arr, qy_arr, label='qy_raw', linewidth=2, color=lighter_green)
plt.plot(t_arr, qz_arr, label='qz_raw', linewidth=2, color=lighter_blue)
plt.title("Quaternion components: raw vs GPR-smoothed (qx, qy, qz)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# compute smooth quaternion-component estimates (as used above)
qx_smooth = qx_arr - f_est_arr[:, 0]
qy_smooth = qy_arr - f_est_arr[:, 1]
qz_smooth = qz_arr - f_est_arr[:, 2]

# Recover scalar part assuming unit quaternions (choose positive root)
qw_arr = np.sqrt(np.maximum(0.0, 1.0 - qx_arr**2 - qy_arr**2 - qz_arr**2))
qw_smooth = np.sqrt(np.maximum(0.0, 1.0 - qx_smooth**2 - qy_smooth**2 - qz_smooth**2))

# Convert quaternion (w,x,y,z) to Tait-Bryan angles (roll, pitch, yaw) in radians, ZYX convention
# roll  = atan2(2*(w*x + y*z), 1 - 2*(x^2 + y^2))
# pitch = asin( clip(2*(w*y - z*x), -1, 1) )
# yaw   = atan2(2*(w*z + x*y), 1 - 2*(y^2 + z^2))

# raw
t0 = 2.0 * (qw_arr * qx_arr + qy_arr * qz_arr)
t1 = 1.0 - 2.0 * (qx_arr**2 + qy_arr**2)
roll_raw = np.arctan2(t0, t1)

t2 = 2.0 * (qw_arr * qy_arr - qz_arr * qx_arr)
t2 = np.clip(t2, -1.0, 1.0)
pitch_raw = np.arcsin(t2)

t3 = 2.0 * (qw_arr * qz_arr + qx_arr * qy_arr)
t4 = 1.0 - 2.0 * (qy_arr**2 + qz_arr**2)
yaw_raw = np.arctan2(t3, t4)

# smooth
t0s = 2.0 * (qw_smooth * qx_smooth + qy_smooth * qz_smooth)
t1s = 1.0 - 2.0 * (qx_smooth**2 + qy_smooth**2)
roll_smooth = np.arctan2(t0s, t1s)

t2s = 2.0 * (qw_smooth * qy_smooth - qz_smooth * qx_smooth)
t2s = np.clip(t2s, -1.0, 1.0)
pitch_smooth = np.arcsin(t2s)

t3s = 2.0 * (qw_smooth * qz_smooth + qx_smooth * qy_smooth)
t4s = 1.0 - 2.0 * (qy_smooth**2 + qz_smooth**2)
yaw_smooth = np.arctan2(t3s, t4s)




plt.figure(figsize=(10, 6))
plt.suptitle("Quaternion-derived Euler angles — raw vs GPR-smoothed")

plt.subplot(3, 1, 1)
lighter_red = "#F5BBBB"
plt.plot(t_arr, roll_raw,  label='roll_raw',  color=lighter_red, linewidth=1.5, alpha=0.5, zorder=1)
plt.plot(t_arr, roll_smooth, label='roll_smooth', color='tab:red', linewidth=2.5, zorder=2)
plt.ylabel('Roll')
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 2)
lighter_green = '#90EE90'
plt.plot(t_arr, pitch_raw,  label='pitch_raw',  color=lighter_green, linewidth=1.5, alpha=0.5, zorder=1)
plt.plot(t_arr, pitch_smooth, label='pitch_smooth', color='tab:green', linewidth=2.5, zorder=2)
plt.ylabel('Pitch')
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 3)
lighter_blue = '#ADD8E6'
plt.plot(t_arr, yaw_raw,  label='yaw_raw',  color=lighter_blue, linewidth=1.5, alpha=0.5, zorder=1)
plt.plot(t_arr, yaw_smooth, label='yaw_smooth', color='tab:blue', linewidth=2.5, zorder=2)
plt.xlabel('Time (s)')
plt.ylabel('Yaw')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('plots/quaternion_euler_angles_raw_vs_gpr_smoothed.svg')
plt.close()



plt.figure(figsize=(10, 6))
plt.plot(lag_time_list, lag_max_list, label='Lag Est', color='r')
plt.title('Lag Estimates vs Time')
plt.xlabel('Time (Sec)')
plt.ylabel('Lag')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/lag_estimates_vs_time.svg')
plt.close()

plt.figure(figsize=(10, 6))
min_len = min(len(f_est_time_list), len(lag_raw_list))
plt.plot(f_est_time_list[:min_len], lag_raw_list[:min_len], label='Raw Lag Signal', color='purple')
plt.title('Raw Signal (qy deviation) vs Time')
plt.xlabel('Time (Sec)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/raw_lag_signal_vs_time.svg')
plt.close()