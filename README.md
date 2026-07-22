# LightPollutionPonds


#### Acoustic indices and features in Python

```
#By Jack A. Greenhalgh. July, 2026.
#Department of Biology, McGill University, 1205 Dr Penfield Ave, Montreal, Quebec, H3A 1B1, Canada.

import os
import numpy as np
import pandas as pd
import librosa
import gc
from scipy.signal import find_peaks, butter, lfilter
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor as Executor, as_completed

# ==============================================================================
# 1. USER CONFIGURATION (CHANGE THESE ONLY)
# ==============================================================================
# Define the frequency range you want to analyze (in Hz)
F_MIN = 100    # Lower limit of the bandpass filter
F_MAX = 47000   # Upper limit of the bandpass filter

# Define the "split point" between Human noise (Anthro) and Nature (Bio)
NDSI_SPLIT = 1000 

# Directory settings
main_directory = r"G:\Light pollution\.wav files subset by treatment"

# ==============================================================================
# 2. AUTOMATIC CALCULATION & STANDARD PARAMETERS
# ==============================================================================
TARGET_SR = int(F_MAX * 2.5)

print(f"--- AUTO-CONFIGURATION ---")
print(f"Analysis Band: {F_MIN} Hz to {F_MAX} Hz")
print(f"Bio Energy:    {NDSI_SPLIT} Hz to {F_MAX} Hz")
print(f"Processing SR: {TARGET_SR} Hz")
print("-" * 26)

low_cut, high_cut = float(F_MIN), float(F_MAX)
bio_min, bio_max = NDSI_SPLIT, F_MAX

# Standard fixed parameters
peak_height_db = -80  
min_peak_dist = int(TARGET_SR / 10) 
n_mfcc = 13  
n_fft = 1024 
hop_length = 256
adi_threshold_db = -50  # dB threshold for Acoustic Diversity Index
adi_bin_step = 1000     # 1 kHz bins for ADI

# ==============================================================================
# 3. SIGNAL PROCESSING FUNCTIONS (ACOUSTIC INDICES)
# ==============================================================================
def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if high >= 0.99: 
        high = 0.99 
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data)

def calculate_bio_energy(S, frequencies, bio_range):
    bio_mask = (frequencies >= bio_range[0]) & (frequencies <= bio_range[1])
    return np.sum(S[bio_mask, :])

def calculate_aci(S_mag):
    """
    Acoustic Complexity Index (ACI)
    Absolute difference between adjacent temporal intensities divided by the first intensity.
    """
    diff = np.abs(np.diff(S_mag, axis=1))
    S_t = S_mag[:, :-1] + 1e-10  # Epsilon to prevent division by zero
    return np.sum(diff / S_t)

def calculate_adi(S_mag, freqs, db_threshold=-50, bin_step=1000):
    """
    Acoustic Diversity Index (ADI)
    Shannon diversity applied to the distribution of acoustic energy across 1 kHz frequency bins.
    """
    # Convert amplitude to dB relative to the maximum signal (normalizes volume differences)
    S_db = librosa.amplitude_to_db(S_mag, ref=np.max)
    
    max_freq = freqs[-1]
    bins = np.arange(0, max_freq + bin_step, bin_step)
    
    proportions = []
    for i in range(len(bins) - 1):
        mask = (freqs >= bins[i]) & (freqs < bins[i+1])
        if not np.any(mask):
            continue
        band_db = S_db[mask, :]
        # Proportion of values in this 1kHz bin above the db threshold
        prop = np.sum(band_db > db_threshold) / band_db.size
        proportions.append(prop)
        
    proportions = np.array(proportions)
    sum_props = np.sum(proportions)
    
    if sum_props == 0:
        return 0.0
        
    # Normalize proportions so they sum to 1
    p = proportions / sum_props
    p = p[p > 0] # Filter out zeros for log calculation
    
    # Shannon Entropy formula
    adi = -np.sum(p * np.log(p))
    return adi

def process_file(foldername, folder_path, filename):
    filepath = os.path.join(folder_path, filename)
    features = {'filename': f"{foldername}_{filename}"}

    try:
        # 1. Load & Downsample
        y, sr = librosa.load(filepath, sr=TARGET_SR)
        if len(y) == 0: return None

        # 2. Bandpass Filter
        y_filtered = butter_bandpass_filter(y, low_cut, high_cut, sr)

        # 3. Frequency Domain Data
        S_mag = np.abs(librosa.stft(y_filtered, n_fft=n_fft, hop_length=hop_length))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        # Extract EXACT indices requested by user table
        features['Bio_Energy'] = calculate_bio_energy(S_mag, freqs, (bio_min, bio_max))
        features['ACI'] = calculate_aci(S_mag)
        features['ADI'] = calculate_adi(S_mag, freqs, db_threshold=adi_threshold_db, bin_step=adi_bin_step)

        # 4. Temporal Analysis
        peaks, _ = find_peaks(np.abs(y_filtered), height=librosa.db_to_amplitude(peak_height_db), distance=min_peak_dist)
        features['Event_Count'] = len(peaks)
        features['ZCR_Mean'] = np.mean(librosa.feature.zero_crossing_rate(y_filtered))
        features['RMS_Mean'] = np.mean(librosa.feature.rms(y=y_filtered))
        
        # 5. MFCCs (1-13)
        mfccs = librosa.feature.mfcc(S=librosa.amplitude_to_db(S_mag + 1e-10), sr=sr, n_mfcc=n_mfcc)
        for i, coeff in enumerate(np.mean(mfccs, axis=1)):
            features[f'MFCC_{i+1}'] = coeff

        # Cleanup
        del y, y_filtered, S_mag, freqs
        gc.collect() 
        return features

    except Exception as e:
        print(f"⚠ Error in {filename}: {e}")
        return None

# ==============================================================================
# 4. NESTED DIRECTORY EXECUTION LOGIC (DIAGNOSTIC MODE)
# ==============================================================================
def main():
    if not os.path.exists(main_directory):
        print(f"❌ ERROR: Main directory '{main_directory}' does not exist.")
        return

    treatment_folders = [f for f in os.listdir(main_directory) if os.path.isdir(os.path.join(main_directory, f))]
    if not treatment_folders:
        print(f"❌ ERROR: No treatment subfolders found in '{main_directory}'.")
        return

    # Add other phase spellings here if the script skips your 2024/2025 folders
    target_phases = ["Phase I", "Phase II", "Phase III"]
    
    for treatment in treatment_folders:
        treatment_path = os.path.join(main_directory, treatment)
        print(f"\n🔍 Checking main folder: {treatment}")
        
        for phase in target_phases:
            phase_path = os.path.join(treatment_path, phase)
            
            if not os.path.exists(phase_path) or not os.path.isdir(phase_path):
                print(f"   ⚠️ Skipped '{phase}': Subfolder does not exist (Check spelling/spaces).")
                continue
                
            wav_files = [f for f in os.listdir(phase_path) if f.lower().endswith('.wav')]
            if not wav_files:
                print(f"   ⚠️ Skipped '{phase}': Subfolder exists, but has NO .wav files inside.")
                continue

            print(f"   🚀 Analyzing: {phase} ({len(wav_files)} files)")
            results = []

            with Executor(max_workers=2) as executor:
                label = f"{treatment}_{phase}"
                futures = {executor.submit(process_file, label, phase_path, f): f for f in wav_files}
                
                for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing"):
                    res = future.result()
                    if res: 
                        results.append(res)

            if results:
                df = pd.DataFrame(results)
                range_label = f"{int(F_MIN)}-{int(F_MAX)}Hz"
                out_name = os.path.join(treatment_path, f"{treatment}_{phase}_Summary_{range_label}")
                
                df.to_csv(f"{out_name}.csv", index=False, encoding='utf-8-sig')
                print(f"   ✨ Success: Saved summary to {out_name}.csv")

if __name__ == "__main__":
    main()
```

#### Spectrograms in Python

```
#By Jack A. Greenhalgh. July, 2026.
#Department of Biology, McGill University, 1205 Dr Penfield Ave, Montreal, Quebec, H3A 1B1, Canada.

import os
import numpy as np
import matplotlib.pyplot as plt
import warnings
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning
from scipy.signal import welch

# Silence the harmless metadata chunk warnings from Scipy
warnings.filterwarnings("ignore", category=WavFileWarning)

# ================= CONFIGURATION =================
# Updated root directory to scan all subfolders containing the treatment .wav files
ROOT_DIRECTORY = r"G:\Light pollution\.wav files subset by treatment"

# Audio parameters
FS = 96000 
NPERSEG = 4096 
MAX_FREQ = 30000 

def generate_isolated_spectrograms():
    print(f"Starting Independent Spectrogram Generation (Sample Rate: {FS}Hz)...")

    if not os.path.exists(ROOT_DIRECTORY):
        print(f"\n[Error] Directory not found: {ROOT_DIRECTORY}")
        return

    # Automatically discover all immediate subdirectories (the treatment folders)
    subfolders = [
        d for d in os.listdir(ROOT_DIRECTORY) 
        if os.path.isdir(os.path.join(ROOT_DIRECTORY, d))
    ]

    # If the provided path has no subfolders, assume the files are directly inside it
    folders_to_process = subfolders if subfolders else [""]

    for folder_name in folders_to_process:
        exp_path = os.path.join(ROOT_DIRECTORY, folder_name)
        display_name = folder_name if folder_name else os.path.basename(ROOT_DIRECTORY)
        
        print(f"\nProcessing Folder: {display_name}")
        
        all_wav_files = []
        
        # Collect .wav files recursively from this specific folder path
        for root, dirs, files in os.walk(exp_path):
            for f in files:
                if f.lower().endswith('.wav'):
                    all_wav_files.append((os.path.join(root, f), f))
        
        if not all_wav_files:
            print(f"  No .wav files found inside {display_name}. Skipping.")
            continue
            
        # Sort chronologically by filename timestamp
        all_wav_files.sort(key=lambda x: x[1])
        print(f"  Found {len(all_wav_files)} unique files for {display_name}.")
        
        exp_psds = []
        freqs = None
        
        for file_path, wav_name in all_wav_files:
            try:
                sample_rate, data = wavfile.read(file_path)
                
                if len(data.shape) > 1:
                    data = data[:, 0]

                if data.dtype == np.int16:
                    data = data.astype(float) / 32768.0
                elif data.dtype == np.int32:
                    data = data.astype(float) / 2147483648.0
                else:
                    data = data.astype(float)

                f_bins, psd = welch(data, fs=FS, nperseg=NPERSEG, scaling='spectrum')
                
                if freqs is None:
                    freqs = f_bins 
                    
                exp_psds.append(psd)

            except Exception as e:
                print(f"  [Error] Could not process {wav_name}: {e}")

        if exp_psds:
            print("  Generating distinct plot...")
            max_idx = np.searchsorted(freqs, MAX_FREQ)
            spectrogram_matrix = np.array(exp_psds).T[1:max_idx, :]
            
            levels_db = 10 * np.log10(spectrogram_matrix + 1e-12)
            plot_freqs = freqs[1:max_idx]
            
            plt.figure(figsize=(16, 6)) 
            
            img = plt.imshow(levels_db, aspect='auto', origin='lower', 
                             extent=[0, len(exp_psds), plot_freqs[0], plot_freqs[-1]],
                             cmap='inferno', 
                             vmin=np.percentile(levels_db, 5), 
                             vmax=np.percentile(levels_db, 95))
            
            plt.title(f'Combined Acoustic Landscape: {display_name} (0-{int(MAX_FREQ/1000)}kHz)', fontsize=16)
            plt.ylabel('Frequency (Hz)', fontsize=12)
            plt.xlabel('Time (Total Minutes processed)', fontsize=12)
            
            cbar = plt.colorbar(img)
            cbar.set_label('Power (dBFS)', fontsize=12)
            
            # Define base output filenames for PNG and PDF
            out_base = f"spectrogram_{display_name}_30_kHz_combined"
            output_path_png = os.path.join(exp_path, f"{out_base}.png")
            output_path_pdf = os.path.join(exp_path, f"{out_base}.pdf")
            
            plt.tight_layout()
            
            # Save as both PNG and PDF formats
            plt.savefig(output_path_png, dpi=300)
            plt.savefig(output_path_pdf, dpi=300)
            plt.close()
            
            print(f"  Saved images:\n    - {output_path_png}\n    - {output_path_pdf}")

    print("\nProcessing complete.")

if __name__ == "__main__":
    generate_isolated_spectrograms()

```

#### PCAs in R 

```
#By Jack A. Greenhalgh. July, 2026.
#Department of Biology, McGill University, 1205 Dr Penfield Ave, Montreal, Quebec, H3A 1B1, Canada.
# ===============================
# 📦 Load Required Libraries
# ===============================
library(dplyr)
library(lubridate)
library(stringr)
library(corrplot)
library(caret)
library(ggplot2)
library(readr)

# ===============================
# 1. Re-read and Combine All Files
# ===============================
folder_path <- "G:/Light pollution/holding folder"

file_list <- list.files(path = folder_path, 
                        pattern = "\\.csv$", 
                        full.names = TRUE)

merged_data <- read_csv(file_list, id = "source_file")

# ===============================
# 2. Re-extract Metadata
# ===============================
metadata <- data.frame(Filename = basename(merged_data$source_file))

metadata <- metadata %>%
  mutate(
    # Extract the base site name
    Site = str_extract(Filename, "^.*?(?=_\\d{2}_\\d{2}_\\d{4})"),
    
    # Standardize OSP_Control naming across dataset
    Site = str_replace(Site, "OSP_Control_ExptHM", "OSP_Control"),
    
    datetime_str = str_extract(Filename, "\\d{8}_\\d{6}"),
    Datetime = as.POSIXct(datetime_str, format = "%Y%m%d_%H%M%S", tz = "UTC"),
    Phase_Raw = str_extract(Filename, "Phase [A-Z]+"),
    Treatment = case_when(
      Phase_Raw == "Phase I"   ~ "Natural darkness (Phase I)",
      Phase_Raw == "Phase II"  ~ "Light treatment (Phase II)",
      Phase_Raw == "Phase III" ~ "Natural darkness (Phase III)",
      TRUE                     ~ "Other"
    )
  )

# ===============================
# 3. Variable Filtering & Rebuild PCA
# ===============================
numeric_data <- merged_data[, 3:21]
initial_vars <- colnames(numeric_data)

# --- 3a. Filter 1: Near-Zero / Zero Variance ---
nzv_cols <- caret::nearZeroVar(numeric_data)

if (length(nzv_cols) > 0) {
  nzv_vars <- initial_vars[nzv_cols]
  data_step1 <- numeric_data[, -nzv_cols, drop = FALSE]
} else {
  nzv_vars <- character(0)
  data_step1 <- numeric_data
}

# --- 3b. Filter 2: High Multicollinearity (r > 0.80) ---
# Adjust cutoff = 0.80 
cor_matrix <- cor(data_step1, use = "pairwise.complete.obs")
high_corr_cols <- caret::findCorrelation(cor_matrix, cutoff = 0.80)

if (length(high_corr_cols) > 0) {
  high_corr_vars <- colnames(data_step1)[high_corr_cols]
  numeric_clean <- data_step1[, -high_corr_cols, drop = FALSE]
} else {
  high_corr_vars <- character(0)
  numeric_clean <- data_step1
}

# Track kept and removed variables
kept_vars <- colnames(numeric_clean)
removed_vars <- setdiff(initial_vars, kept_vars)

# --- 3c. Print Summary of Removed Variables ---
cat("\n==========================================\n")
cat("🔍 VARIABLE FILTERING SUMMARY\n")
cat("==========================================\n")
cat("Total Initial Variables :", length(initial_vars), "\n")
cat("Total Kept Variables    :", length(kept_vars), "\n")
cat("Total Removed Variables :", length(removed_vars), "\n")
cat("------------------------------------------\n")

if (length(removed_vars) > 0) {
  if (length(nzv_vars) > 0) {
    cat("\n❌ Removed due to Near-Zero Variance (", length(nzv_vars), "):\n", sep = "")
    cat(paste("  -", nzv_vars), sep = "\n")
  }
  
  if (length(high_corr_vars) > 0) {
    cat("\n❌ Removed due to High Correlation (r > 0.980 (", length(high_corr_vars), "):\n", sep = "")
    cat(paste("  -", high_corr_vars), sep = "\n")
  }
} else {
  cat("\n✅ No variables were removed during filtering.\n")
}

cat("\n✅ Kept Variables for PCA (", length(kept_vars), "):\n", sep = "")
cat(paste("  +", kept_vars), sep = "\n")
cat("==========================================\n\n")

# --- 3d. Run PCA on Cleaned Numeric Data ---
pca_res <- prcomp(numeric_clean, center = TRUE, scale. = TRUE)
var_explained <- round(100 * (pca_res$sdev^2 / sum(pca_res$sdev^2)), 1)

pca_scores <- as.data.frame(pca_res$x)
pca_scores$Site <- metadata$Site
pca_scores$Treatment <- metadata$Treatment

# Filter data for plotting
pca_scores_filtered <- pca_scores %>%
  filter(Treatment != "Other") %>%
  mutate(
    Treatment = factor(Treatment, levels = c("Natural darkness (Phase I)", 
                                             "Light treatment (Phase II)", 
                                             "Natural darkness (Phase III)")),
    Site = factor(Site)
  )

# ===============================
# 🎨 Global PCA Plot Aesthetics
# ===============================
Treatment_colors <- c(
  "Natural darkness (Phase I)" = "gray60",
  "Light treatment (Phase II)" = "#FFC300",
  "Natural darkness (Phase III)" = "gray60"
)

# =========================================================
# 📊 PLOT 1: Between Site Diversity (Excludes OSP_Control)
# =========================================================
target_sites_p1 <- c("EF", "FF", "OSP_3", "UoBBG_1")

plot_data_p1 <- pca_scores_filtered %>%
  filter(Site %in% target_sites_p1) %>%
  mutate(Site = factor(Site, levels = target_sites_p1))

p1 <- ggplot(plot_data_p1, aes(x = PC1, y = PC2, color = Treatment, shape = Treatment)) +
  geom_point(size = 2, alpha = 0.7) +
  stat_ellipse(aes(group = Treatment), level = 0.95, linetype = 2, size = 1) + 
  scale_color_manual(values = Treatment_colors) + 
  theme_bw() +
  labs(
    x = paste0("PC1 (", sprintf("%.1f", var_explained[1]), "%)"),
    y = paste0("PC2 (", sprintf("%.1f", var_explained[2]), "%)"),
    color = "Treatment", 
    shape = "Treatment"        
  ) +
  facet_grid(Site ~ Treatment)

print(p1)

ggsave("Between_Site_PCA.pdf", plot = p1, width = 10, height = 10, dpi = 300)
ggsave("Between_Site_PCA.png", plot = p1, width = 10, height = 10, dpi = 300)

# =========================================================
# 📊 PLOT 2: Within Site Diversity (Includes OSP_Control at Bottom)
# =========================================================
target_sites_p2 <- c("OSP_1", "OSP_2", "OSP_3", "OSP_Control")

plot_data_p2_combined <- pca_scores_filtered %>%
  filter(Site %in% target_sites_p2) %>%
  mutate(
    Site = factor(Site, levels = c("OSP_1", "OSP_2", "OSP_3", "OSP_Control")),
    is_control = (Site == "OSP_Control")
  )

exp_data_p2 <- filter(plot_data_p2_combined, !is_control)
control_data_p2 <- filter(plot_data_p2_combined, is_control)

p2_unified <- ggplot() +
  
  # --- Experimental Sites ---
  geom_point(
    data = exp_data_p2,
    aes(x = PC1, y = PC2, color = Treatment, shape = Treatment),
    size = 2, alpha = 0.7
  ) +
  stat_ellipse(
    data = exp_data_p2,
    aes(x = PC1, y = PC2, color = Treatment, group = Treatment),
    level = 0.95, linetype = 2, size = 1
  ) +
  
  # --- Control Site Row ---
  geom_point(
    data = control_data_p2,
    aes(x = PC1, y = PC2),
    color = "gray60", shape = 16, size = 2, alpha = 0.7
  ) +
  stat_ellipse(
    data = control_data_p2,
    aes(x = PC1, y = PC2, group = Treatment),
    color = "gray60", level = 0.95, linetype = 2, size = 1
  ) +
  
  scale_color_manual(values = Treatment_colors) +
  theme_bw() +
  labs(
    x = paste0("PC1 (", sprintf("%.1f", var_explained[1]), "%)"),
    y = paste0("PC2 (", sprintf("%.1f", var_explained[2]), "%)"),
    color = "Treatment",
    shape = "Treatment"
  ) +
  facet_grid(Site ~ Treatment)

print(p2_unified)

ggsave("Within_Site_OSP_with_Control_PCA.pdf", plot = p2_unified, width = 10, height = 10, dpi = 300)
ggsave("Within_Site_OSP_with_Control_PCA.png", plot = p2_unified, width = 10, height = 10, dpi = 300)

# =========================================================
# 📝 REPORTING & LOADINGS
# =========================================================
loadings <- as.data.frame(pca_res$rotation)
loadings$Variable <- rownames(loadings)

cat("\nTop PC1 Loadings:\n")
print(
  loadings %>%
    arrange(desc(abs(PC1))) %>%
    select(Variable, PC1)
)

cat("\nTop PC2 Loadings:\n")
print(
  loadings %>%
    arrange(desc(abs(PC2))) %>%
    select(Variable, PC2)
)
```
