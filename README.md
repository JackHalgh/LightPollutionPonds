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

#### Global PERMANOVA

```
#By Jack A. Greenhalgh. Dec, 2026.
#Department of Biology, McGill University, 1205 Dr Penfield Ave, Montreal, Quebec, H3A 1B1, Canada.
# ==============================================================================
# PART 1 OF 3: DATA SETUP, PHASE AGGREGATION & GLOBAL PERMANOVA ACROSS PONDS
#              (SAMPLING UNIT = EXPERIMENTAL PHASE, n = 18 LIT + 3 CONTROL)
# ==============================================================================
library(tidyverse)
library(vegan)
library(caret)
library(lme4)
library(lmerTest)
library(emmeans)

# ==============================================================================
# 1.0. DATA IMPORT, PARSING, COLLINEARITY PRUNING & PHASE AGGREGATION
# ==============================================================================

excluded_patterns <- "UoBBG_2_16_06_2026_All_Phases|OSP_4_10_06_2026_All_Phases|^PERMANOVA_|^Acoustic_index_|^Part[123]_"

txt_files <- list.files(pattern = "\\.txt$", ignore.case = TRUE, full.names = TRUE) |>
  discard(\(f) str_detect(basename(f), excluded_patterns))

message("Loaded ", length(txt_files), " TXT files:")
print(basename(txt_files))

read_acoustic_txt <- function(f) {
  first_line <- read_lines(f, n_max = 1)
  df <- if (str_detect(first_line, "\t")) {
    read_tsv(f, show_col_types = FALSE)
  } else {
    read_csv(f, show_col_types = FALSE)
  }
  if (!"filename" %in% names(df)) {
    alt_col <- intersect(c("file", "File", "Filename", "filepath", "file_name"), names(df))[1]
    if (!is.na(alt_col)) {
      df <- rename(df, filename = all_of(alt_col))
    }
  }
  df
}

combined_data <- txt_files |>
  set_names(basename) |>
  map(read_acoustic_txt) |>
  list_rbind(names_to = "source_file")

phase_levels <- c("Phase I", "Phase II", "Phase III")

df_parsed <- combined_data |>
  mutate(
    # Match Phase_III / Phase III first, then II, then I so 'I' never matches inside 'II' or 'III'
    phase = case_when(
      str_detect(filename, "Phase[_ ]III_") ~ "Phase III",
      str_detect(filename, "Phase[_ ]II_")  ~ "Phase II",
      str_detect(filename, "Phase[_ ]I_")   ~ "Phase I",
      TRUE ~ NA_character_
    ),
    treatment     = if_else(str_detect(filename, "^OSP_Control"), "Control", "Light"),
    deployment_id = str_extract(filename, "^.*?(?=_Phase[_ ])"),
    pond          = str_extract(filename, "^[A-Za-z]+"),
    Site = str_extract(deployment_id, "^.*?(?=_\\d{2}_\\d{2}_\\d{4})") |>
      str_replace("OSP_Control_ExptHM", "OSP_Control"),
    Treatment = case_when(
      phase == "Phase I"   ~ "Natural darkness (Phase I)",
      phase == "Phase II"  ~ "Light treatment (Phase II)",
      phase == "Phase III" ~ "Natural darkness (Phase III)",
      TRUE                 ~ NA_character_
    )
  ) |>
  filter(!is.na(phase)) |>
  mutate(
    treatment = factor(treatment, levels = c("Control", "Light")),
    phase     = factor(phase, levels = phase_levels),
    Treatment = factor(Treatment, levels = c(
      "Natural darkness (Phase I)",
      "Light treatment (Phase II)",
      "Natural darkness (Phase III)"
    ))
  )

# Audit raw files & prune collinear indices (|r| > 0.80) on the 6 lit deployments
df_light_files <- df_parsed |>
  filter(treatment == "Light")

exclude_meta_cols <- c(
  "source_file", "filename", "filepath", "file",
  "phase", "treatment", "deployment_id", "pond", "Site", "Treatment"
)

raw_light_indices <- df_light_files |>
  select(-any_of(exclude_meta_cols)) |>
  select(where(is.numeric)) |>
  as.data.frame()

n_all_zero_rows  <- sum(apply(raw_light_indices, 1, \(r) all(r == 0, na.rm = TRUE)))
n_nonfinite_rows <- sum(!complete.cases(raw_light_indices) | apply(raw_light_indices, 1, \(r) any(!is.finite(r))))

if (n_nonfinite_rows > 0) {
  valid_row_idx     <- complete.cases(raw_light_indices) & apply(raw_light_indices, 1, \(r) all(is.finite(r)))
  df_light_files    <- df_light_files[valid_row_idx, ]
  raw_light_indices <- raw_light_indices[valid_row_idx, , drop = FALSE]
  df_parsed         <- df_parsed |>
    filter(treatment == "Control" | filename %in% df_light_files$filename)
}

data_finite <- raw_light_indices |>
  select(where(\(x) all(is.finite(x)) && isTRUE(sd(x) > 0))) |>
  as.data.frame()

nzv_cols   <- caret::nearZeroVar(data_finite)
data_step1 <- if (length(nzv_cols) > 0) data_finite[, -nzv_cols, drop = FALSE] else data_finite

cor_matrix     <- cor(data_step1, use = "pairwise.complete.obs")
high_corr_cols <- caret::findCorrelation(cor_matrix, cutoff = 0.80)
data_clean     <- if (length(high_corr_cols) > 0) data_step1[, -high_corr_cols, drop = FALSE] else data_step1

kept_vars <- colnames(data_clean)

# ------------------------------------------------------------------------------
# AGGREGATE TO THE EXPERIMENTAL PHASE SAMPLING UNIT (deployment_id x phase)
# Every 1-h experimental phase becomes a single multivariate observation
# ------------------------------------------------------------------------------
df_phase_all <- df_parsed |>
  group_by(treatment, pond, Site, deployment_id, phase, Treatment) |>
  summarise(
    n_files = n(),
    across(all_of(kept_vars), \(x) mean(x, na.rm = TRUE)),
    .groups = "drop"
  ) |>
  arrange(treatment, pond, deployment_id, phase)

df_phase_light <- df_phase_all |>
  filter(treatment == "Light") |>
  droplevels()

df_phase_control <- df_phase_all |>
  filter(treatment == "Control") |>
  droplevels()

cat("\n==============================================================================\n")
cat("SAMPLING UNIT VERIFICATION: EXPERIMENTAL PHASES (deployment_id x phase)\n")
cat("==============================================================================\n")
cat("Empty rows removed      :", n_all_zero_rows, "| Non-finite rows removed :", n_nonfinite_rows, "\n")
cat("Kept uncorrelated indices (", length(kept_vars), "): ", paste(kept_vars, collapse = ", "), "\n", sep = "")
cat("Total experimental phases:", nrow(df_phase_all),
    "(", nrow(df_phase_light), "lit phases across", n_distinct(df_phase_light$deployment_id), "deployments +",
    nrow(df_phase_control), "unlit control phases)\n\n")
print(
  df_phase_all |> select(treatment, pond, Site, deployment_id, phase, n_files),
  n = Inf
)
cat("==============================================================================\n\n")

# Shared standardization & distance helpers anchored to the 18 lit phase units
# (Retained in environment for Parts 2 and 3)
scale_kept_vars <- function(df, vars = kept_vars) {
  df |>
    select(all_of(vars)) |>
    select(where(\(x) all(is.finite(x)) && isTRUE(sd(x) > 0))) |>
    scale()
}

global_center <- colMeans(df_phase_light[, kept_vars], na.rm = TRUE)
global_scale  <- apply(df_phase_light[, kept_vars], 2, sd, na.rm = TRUE)

project_global_z <- function(df) {
  scale(as.matrix(df[, kept_vars, drop = FALSE]), center = global_center, scale = global_scale)
}

format_p_value <- function(x) {
  ifelse(is.na(x), "—", ifelse(x < 0.001, "< 0.001", sprintf("%.3f", x)))
}

# ==============================================================================
# 1.1. GLOBAL PERMANOVA & PERMDISP ACROSS PONDS (n = 18 LIT PHASES)
# ==============================================================================
cat("\n##############################################################################\n")
cat("PART 1: GLOBAL PERMANOVA MODEL ACROSS PONDS (SAMPLING UNIT = PHASE)\n")
cat("##############################################################################\n")

mat_phase_light <- scale_kept_vars(df_phase_light)

# Restricted permutations: phase means are permuted only within their own deployment
perm_global_blocks <- permute::how(
  nperm  = 999,
  blocks = df_phase_light$deployment_id
)

cat("\n--- 1A. Global Phase PERMANOVA (n = 18 phase units, blocked by deployment) ---\n")
set.seed(42)
perm_agg_global <- adonis2(
  mat_phase_light ~ deployment_id + phase,
  data = df_phase_light,
  method = "euclidean",
  permutations = perm_global_blocks,
  by = "margin"
)
print(perm_agg_global)

disp_agg <- betadisper(dist(mat_phase_light, method = "euclidean"), df_phase_light$phase)
cat("\n--- 1A-disp. Global Phase PERMDISP (n = 18 phase units) ---\n")
print(anova(disp_agg))
set.seed(42)
pdisp_agg <- permutest(disp_agg, permutations = perm_global_blocks)
print(pdisp_agg)

# ==============================================================================
# 1.2. PAIRWISE PHASE CONTRASTS (n = 12 LIT PHASES PER CONTRAST; BLOCKED)
# ==============================================================================
run_global_phase_pairwise <- function(p1, p2) {
  idx     <- df_phase_light$phase %in% c(p1, p2)
  sub_df  <- droplevels(df_phase_light[idx, ])
  sub_mat <- mat_phase_light[idx, ]
  
  perm_pair <- permute::how(
    nperm  = 999,
    blocks = sub_df$deployment_id
  )
  
  set.seed(42)
  res <- adonis2(
    sub_mat ~ deployment_id + phase,
    data = sub_df,
    method = "euclidean",
    permutations = perm_pair,
    by = "margin"
  )
  
  disp <- betadisper(dist(sub_mat, method = "euclidean"), sub_df$phase)
  set.seed(42)
  pdisp <- permutest(disp, permutations = perm_pair)
  
  c1 <- colMeans(sub_mat[sub_df$phase == p1, , drop = FALSE])
  c2 <- colMeans(sub_mat[sub_df$phase == p2, , drop = FALSE])
  
  tibble(
    Analysis_Block   = "1B. Global Pairwise Phase Contrasts (n = 12 phase units; Blocked)",
    Term_or_Contrast = paste(p1, "vs", p2),
    n_phases         = nrow(sub_df),
    Centroid_Dist    = round(sqrt(sum((c1 - c2)^2)), 2),
    df               = paste0(res["phase", "Df"], ", ", res["Residual", "Df"]),
    Pseudo_F         = round(res["phase", "F"], 2),
    R2_pct           = round(res["phase", "R2"] * 100, 2),
    p_value          = res["phase", "Pr(>F)"],
    PERMDISP_F       = round(pdisp$tab$F[1], 2),
    PERMDISP_p       = pdisp$tab$`Pr(>F)`[1]
  )
}

pairwise_global_phases <- bind_rows(
  run_global_phase_pairwise("Phase II", "Phase I"),
  run_global_phase_pairwise("Phase II", "Phase III"),
  run_global_phase_pairwise("Phase I", "Phase III")
) |>
  mutate(p_adj_BH = p.adjust(p_value, method = "BH"))

# ==============================================================================
# 1.3. UNLIT TEMPORAL CONTROL BENCHMARK (OSP_Control, n = 3 PHASES)
# ==============================================================================
mat_control_z <- project_global_z(df_phase_control)

calc_control_dist <- function(p1, p2) {
  v1 <- colMeans(mat_control_z[df_phase_control$phase == p1, , drop = FALSE])
  v2 <- colMeans(mat_control_z[df_phase_control$phase == p2, , drop = FALSE])
  round(sqrt(sum((v1 - v2)^2)), 2)
}

control_benchmark_rows <- tibble(
  Analysis_Block   = "1C. Unlit Control Benchmark (OSP_Control, n = 3 phase units; descriptive)",
  Term_or_Contrast = c(
    "Phase II vs Phase I (unlit control, n = 1 deployment)",
    "Phase II vs Phase III (unlit control, n = 1 deployment)",
    "Phase I vs Phase III (unlit control, n = 1 deployment)"
  ),
  n_phases         = c(2L, 2L, 2L),
  Centroid_Dist    = c(
    calc_control_dist("Phase II", "Phase I"),
    calc_control_dist("Phase II", "Phase III"),
    calc_control_dist("Phase I", "Phase III")
  ),
  df               = "—",
  Pseudo_F         = NA_real_,
  R2_pct           = NA_real_,
  p_value          = NA_real_,
  p_adj_BH         = NA_real_,
  PERMDISP_F       = NA_real_,
  PERMDISP_p       = NA_real_
)

mean_lit_dist <- round(mean(c(
  pairwise_global_phases$Centroid_Dist[pairwise_global_phases$Term_or_Contrast == "Phase II vs Phase I"],
  pairwise_global_phases$Centroid_Dist[pairwise_global_phases$Term_or_Contrast == "Phase II vs Phase III"],
  pairwise_global_phases$Centroid_Dist[pairwise_global_phases$Term_or_Contrast == "Phase I vs Phase III"]
)), 2)

# ==============================================================================
# 1.4. EXPORT PART 1 SUMMARY TABLE
# ==============================================================================
part1_summary_table <- bind_rows(
  tibble(
    Analysis_Block   = "1A. Global Phase Model Across Ponds (n = 18 phase units; Blocked)",
    Term_or_Contrast = "Global Phase effect (Phase I vs. II vs. III)",
    n_phases         = nrow(df_phase_light),
    Centroid_Dist    = mean_lit_dist,
    df               = paste0(perm_agg_global["phase", "Df"], ", ", perm_agg_global["Residual", "Df"]),
    Pseudo_F         = round(perm_agg_global["phase", "F"], 2),
    R2_pct           = round(perm_agg_global["phase", "R2"] * 100, 2),
    p_value          = perm_agg_global["phase", "Pr(>F)"],
    p_adj_BH         = NA_real_,
    PERMDISP_F       = round(pdisp_agg$tab$F[1], 2),
    PERMDISP_p       = pdisp_agg$tab$`Pr(>F)`[1]
  ),
  pairwise_global_phases,
  control_benchmark_rows
) |>
  mutate(
    Pseudo_F   = ifelse(is.na(Pseudo_F), "—", sprintf("%.2f", Pseudo_F)),
    R2_pct     = ifelse(is.na(R2_pct), "—", sprintf("%.2f", R2_pct)),
    p_value    = format_p_value(p_value),
    p_adj_BH   = format_p_value(p_adj_BH),
    PERMDISP_F = ifelse(is.na(PERMDISP_F), "—", sprintf("%.2f", PERMDISP_F)),
    PERMDISP_p = format_p_value(PERMDISP_p)
  ) |>
  select(
    Analysis_Block, Term_or_Contrast, n_phases, Centroid_Dist,
    df, Pseudo_F, R2_pct, p_value, p_adj_BH, PERMDISP_F, PERMDISP_p
  )

cat("\n--- PART 1 SUMMARY TABLE (SAMPLING UNIT = EXPERIMENTAL PHASE) ---\n")
print(part1_summary_table, n = Inf, width = Inf)
write_csv(part1_summary_table, "Part1_Global_Phase_PERMANOVA.csv")
cat("\nPart 1 complete. Ready for Part 2.\n")
```

#### Site-specific PERMANOVA

```
#By Jack A. Greenhalgh. Dec, 2026.
#Department of Biology, McGill University, 1205 Dr Penfield Ave, Montreal, Quebec, H3A 1B1, Canada.

# ==============================================================================
# PART 2 OF 3: SITE (POND)-SPECIFIC PERMANOVA MODELS
#              (SAMPLING UNIT = EXPERIMENTAL PHASE, deployment_id x phase)
# ==============================================================================
stopifnot(
  exists("df_phase_all"),
  exists("df_phase_light"),
  exists("kept_vars"),
  exists("phase_levels"),
  exists("scale_kept_vars"),
  exists("project_global_z"),
  exists("format_p_value")
)

cat("\n##############################################################################\n")
cat("PART 2: SITE (POND)-SPECIFIC PERMANOVA MODELS (SAMPLING UNIT = PHASE)\n")
cat("##############################################################################\n")

# ==============================================================================
# 2.1. HELPER FUNCTIONS FOR POND & SITE PHASE SUBSETS
# ==============================================================================
analyze_subset_phases <- function(sub_phase_df, group_label) {
  sub_phase_df <- sub_phase_df |>
    filter(!is.na(deployment_id), !is.na(phase)) |>
    mutate(
      deployment_id = factor(deployment_id),
      phase         = factor(as.character(phase), levels = phase_levels)
    ) |>
    droplevels() |>
    arrange(deployment_id, phase)
  
  n_dep         <- n_distinct(sub_phase_df$deployment_id)
  n_phase_units <- nrow(sub_phase_df)
  total_files   <- sum(sub_phase_df$n_files)
  
  # Project into common global standardized space for descriptive centroid shift distances
  global_z_mat <- project_global_z(sub_phase_df)
  
  calc_centroid_dist <- function(p1, p2) {
    c1 <- colMeans(global_z_mat[sub_phase_df$phase == p1, , drop = FALSE])
    c2 <- colMeans(global_z_mat[sub_phase_df$phase == p2, , drop = FALSE])
    round(sqrt(sum((c1 - c2)^2)), 2)
  }
  
  mean_global_shift <- round(mean(c(
    calc_centroid_dist("Phase II", "Phase I"),
    calc_centroid_dist("Phase II", "Phase III"),
    calc_centroid_dist("Phase I", "Phase III")
  )), 2)
  
  phase_counts <- sub_phase_df |> count(deployment_id, name = "n_phases")
  complete_design <- (
    nrow(phase_counts) == n_dep &&
      all(phase_counts$n_phases == length(phase_levels)) &&
      n_phase_units == n_dep * length(phase_levels)
  )
  
  # Single-deployment sites (k = 1, n = 3 phase units) lack deployment replication
  # for inferential p-values; report centroid distances descriptively
  if (n_dep < 2 || !complete_design) {
    reason <- if (n_dep < 2) "k = 1 deployment; descriptive only" else "incomplete phase coverage"
    message(group_label, ": inferential tests skipped (", reason, ").")
    
    make_desc_row <- function(comparison, selected_phases, dist_val) {
      sel <- sub_phase_df |> filter(as.character(phase) %in% selected_phases)
      tibble(
        Group            = group_label,
        n_deployments    = n_dep,
        n_phases         = nrow(sel),
        total_files      = sum(sel$n_files),
        Term_or_Contrast = paste0(comparison, " (", reason, ")"),
        Centroid_Dist    = dist_val,
        df               = "—",
        Pseudo_F         = NA_real_,
        R2_pct           = NA_real_,
        p_value          = NA_real_,
        p_adj_BH         = NA_real_,
        PERMDISP_F       = NA_real_,
        PERMDISP_p       = NA_real_
      )
    }
    
    return(bind_rows(
      make_desc_row("Global Phase (Phase I vs. II vs. III)", phase_levels, mean_global_shift),
      make_desc_row("Phase II vs Phase I", c("Phase I", "Phase II"), calc_centroid_dist("Phase II", "Phase I")),
      make_desc_row("Phase II vs Phase III", c("Phase II", "Phase III"), calc_centroid_dist("Phase II", "Phase III")),
      make_desc_row("Phase I vs Phase III", c("Phase I", "Phase III"), calc_centroid_dist("Phase I", "Phase III"))
    ))
  }
  
  # Multi-deployment pond (OSP: k = 3 deployments, n = 9 phase units)
  # Note: Global test has (3!)^3 = 216 exact permutations (min p = 0.005);
  # pairwise contrasts have (2!)^3 = 8 exact permutations (min p = 0.125)
  phase_mat <- scale_kept_vars(sub_phase_df)
  
  perm_pond <- permute::how(
    nperm  = 999,
    blocks = sub_phase_df$deployment_id
  )
  
  set.seed(42)
  glob_res <- adonis2(
    phase_mat ~ deployment_id + phase,
    data = sub_phase_df,
    method = "euclidean",
    permutations = perm_pond,
    by = "margin"
  )
  
  disp <- betadisper(dist(phase_mat, method = "euclidean"), sub_phase_df$phase)
  set.seed(42)
  pdisp <- permutest(disp, permutations = perm_pond)
  
  glob_row <- tibble(
    Group            = group_label,
    n_deployments    = n_dep,
    n_phases         = n_phase_units,
    total_files      = total_files,
    Term_or_Contrast = "Global Phase (Phase I vs. II vs. III)",
    Centroid_Dist    = mean_global_shift,
    df               = paste0(glob_res["phase", "Df"], ", ", glob_res["Residual", "Df"]),
    Pseudo_F         = round(glob_res["phase", "F"], 2),
    R2_pct           = round(glob_res["phase", "R2"] * 100, 2),
    p_value          = glob_res["phase", "Pr(>F)"],
    p_adj_BH         = NA_real_,
    PERMDISP_F       = round(pdisp$tab$F[1], 2),
    PERMDISP_p       = pdisp$tab$`Pr(>F)`[1]
  )
  
  run_pond_pairwise <- function(p1, p2) {
    idx      <- sub_phase_df$phase %in% c(p1, p2)
    pair_df  <- droplevels(sub_phase_df[idx, , drop = FALSE])
    pair_mat <- phase_mat[idx, , drop = FALSE]
    
    perm_pair <- permute::how(
      nperm  = 999,
      blocks = pair_df$deployment_id
    )
    
    set.seed(42)
    pair_res <- adonis2(
      pair_mat ~ deployment_id + phase,
      data = pair_df,
      method = "euclidean",
      permutations = perm_pair,
      by = "margin"
    )
    
    pair_disp <- betadisper(dist(pair_mat, method = "euclidean"), pair_df$phase)
    set.seed(42)
    pair_pdisp <- permutest(pair_disp, permutations = perm_pair)
    
    tibble(
      Group            = group_label,
      n_deployments    = n_dep,
      n_phases         = nrow(pair_df),
      total_files      = sum(pair_df$n_files),
      Term_or_Contrast = paste(p1, "vs", p2),
      Centroid_Dist    = calc_centroid_dist(p1, p2),
      df               = paste0(pair_res["phase", "Df"], ", ", pair_res["Residual", "Df"]),
      Pseudo_F         = round(pair_res["phase", "F"], 2),
      R2_pct           = round(pair_res["phase", "R2"] * 100, 2),
      p_value          = pair_res["phase", "Pr(>F)"],
      p_adj_BH         = NA_real_,
      PERMDISP_F       = round(pair_pdisp$tab$F[1], 2),
      PERMDISP_p       = pair_pdisp$tab$`Pr(>F)`[1]
    )
  }
  
  pw_rows <- bind_rows(
    run_pond_pairwise("Phase II", "Phase I"),
    run_pond_pairwise("Phase II", "Phase III"),
    run_pond_pairwise("Phase I", "Phase III")
  ) |>
    mutate(p_adj_BH = p.adjust(p_value, method = "BH"))
  
  bind_rows(glob_row, pw_rows)
}

format_part2_table <- function(tbl) {
  tbl |>
    mutate(
      Pseudo_F   = ifelse(is.na(Pseudo_F), "—", sprintf("%.2f", Pseudo_F)),
      R2_pct     = ifelse(is.na(R2_pct), "—", sprintf("%.2f", R2_pct)),
      p_value    = format_p_value(p_value),
      p_adj_BH   = format_p_value(p_adj_BH),
      PERMDISP_F = ifelse(is.na(PERMDISP_F), "—", sprintf("%.2f", PERMDISP_F)),
      PERMDISP_p = format_p_value(PERMDISP_p)
    )
}

# ==============================================================================
# 2A. POND-SPECIFIC PHASE-LEVEL MODELS (EF, FF, OSP, UoBBG)
# ==============================================================================
pond_levels <- c("EF", "FF", "OSP", "UoBBG")

part2a_pond_table <- map_dfr(pond_levels, \(p) {
  df_phase_light |>
    filter(pond == p) |>
    analyze_subset_phases(group_label = paste0("Pond: ", p))
}) |>
  format_part2_table()

cat("\n--- 2A. Pond-Specific Phase-Level PERMANOVA & Centroid Shifts ---\n")
print(part2a_pond_table, n = Inf, width = Inf)
write_csv(part2a_pond_table, "Part2A_Pond_Phase_PERMANOVA.csv")

# ==============================================================================
# 2B. SITE-SPECIFIC PHASE-LEVEL DESCRIPTIVE SHIFTS (ALL 7 DEPLOYMENTS)
# ==============================================================================
site_levels <- c("EF", "FF", "OSP_1", "OSP_2", "OSP_3", "UoBBG_1", "OSP_Control")

part2b_site_table <- map_dfr(site_levels, \(s) {
  df_phase_all |>
    filter(Site == s) |>
    analyze_subset_phases(group_label = paste0("Site: ", s))
}) |>
  format_part2_table()

cat("\n--- 2B. Site-Specific Phase-Level Descriptive Centroid Shifts (All 7 Nights) ---\n")
print(part2b_site_table, n = Inf, width = Inf)
write_csv(part2b_site_table, "Part2B_Site_Phase_Descriptive.csv")

# ==============================================================================
# 2C. EXPORT THE 21 DEPLOYMENT-PHASE MEAN PROFILES
# ==============================================================================
write_csv(df_phase_all, "Part2C_Deployment_Phase_Mean_Profiles.csv")
cat("\nPart 2 complete (exported Part2A, Part2B, and Part2C CSVs). Ready for Part 3.\n")


```

#### PCAs in R 

```
#By Jack A. Greenhalgh. Dec, 2026.
#Department of Biology, McGill University, 1205 Dr Penfield Ave, Montreal, Quebec, H3A 1B1, Canada.
# ==============================================================================
# PART 3: PCA ORDINATION BIVARIATE NORMALITY CHECKS
# ==============================================================================
cat("\n##############################################################################\n")
cat("PART 3: PCA ORDINATION & BIVARIATE NORMALITY\n")
cat("##############################################################################\n")

df_all_valid <- df_parsed |>
  mutate(
    treatment = factor(treatment, levels = c("Control", "Light")),
    phase     = factor(phase, levels = c("Phase I", "Phase II", "Phase III"))
  )

numeric_clean <- df_all_valid |>
  select(all_of(kept_vars)) |>
  as.data.frame()

pca_res <- prcomp(numeric_clean, center = TRUE, scale. = TRUE)
var_explained <- round(100 * (pca_res$sdev^2 / sum(pca_res$sdev^2)), 1)

pca_scores <- as_tibble(pca_res$x) |>
  mutate(
    deployment_id = df_all_valid$deployment_id,
    pond          = df_all_valid$pond,
    Site          = factor(df_all_valid$Site),
    phase         = df_all_valid$phase,
    Treatment     = df_all_valid$Treatment
  )

# Helper to flag points falling outside each group's 95% normal confidence ellipse
# Matches ggplot2::stat_ellipse(type = "norm", level = 0.95)
flag_ellipse_outliers <- function(data, ..., level = 0.95) {
  cutoff <- qchisq(level, df = 2)
  data |>
    group_by(...) |>
    mutate(
      is_outside_ellipse = if (n() >= 3) {
        d2 <- mahalanobis(
          x      = cbind(PC1, PC2),
          center = colMeans(cbind(PC1, PC2), na.rm = TRUE),
          cov    = cov(cbind(PC1, PC2), use = "complete.obs")
        )
        d2 > cutoff
      } else {
        TRUE
      }
    ) |>
    ungroup()
}

# Distinct styling so overlapping Phases I, II, and III remain distinguishable in one panel
Treatment_colors <- c(
  "Natural darkness (Phase I)"   = "gray55",
  "Light treatment (Phase II)"   = "#FFC300",
  "Natural darkness (Phase III)" = "#3B82F6"
)

Treatment_shapes <- c(
  "Natural darkness (Phase I)"   = 16, # Circle
  "Light treatment (Phase II)"   = 17, # Triangle
  "Natural darkness (Phase III)" = 15  # Square
)

Treatment_linetypes <- c(
  "Natural darkness (Phase I)"   = "dashed",
  "Light treatment (Phase II)"   = "solid",
  "Natural darkness (Phase III)" = "dotted"
)

# 3A. Plot 1: Between-Site Diversity (Overlaid Phases per Pond; Outliers Only)
target_sites_p1 <- c("EF", "FF", "OSP_3", "UoBBG_1")

plot_data_p1 <- pca_scores |>
  filter(Site %in% target_sites_p1) |>
  mutate(Site = factor(Site, levels = target_sites_p1)) |>
  flag_ellipse_outliers(Site, Treatment, level = 0.95)

p1 <- ggplot(plot_data_p1, aes(x = PC1, y = PC2, color = Treatment, shape = Treatment, linetype = Treatment)) +
  stat_ellipse(aes(group = Treatment), type = "norm", level = 0.95, linewidth = 1) +
  geom_point(
    data  = filter(plot_data_p1, is_outside_ellipse),
    size  = 2,
    alpha = 0.8
  ) +
  scale_color_manual(values = Treatment_colors) +
  scale_shape_manual(values = Treatment_shapes) +
  scale_linetype_manual(values = Treatment_linetypes) +
  theme_bw() +
  labs(
    x        = paste0("PC1 (", sprintf("%.1f", var_explained[1]), "%)"),
    y        = paste0("PC2 (", sprintf("%.1f", var_explained[2]), "%)"),
    color    = "Treatment",
    shape    = "Treatment",
    linetype = "Treatment"
  ) +
  facet_wrap(~ Site, ncol = 2)

print(p1)
ggsave("Between_Site_PCA_pruned.pdf", plot = p1, width = 8, height = 8, dpi = 300)
ggsave("Between_Site_PCA_pruned.png", plot = p1, width = 8, height = 8, dpi = 300)

# 3B. Plot 2: Within-Site Diversity at OSP (Overlaid Phases per Pond; Outliers Only)
target_sites_p2 <- c("OSP_1", "OSP_2", "OSP_3", "OSP_Control")

plot_data_p2_combined <- pca_scores |>
  filter(Site %in% target_sites_p2) |>
  mutate(
    Site       = factor(Site, levels = target_sites_p2),
    is_control = (Site == "OSP_Control")
  ) |>
  flag_ellipse_outliers(Site, Treatment, level = 0.95)

exp_data_p2     <- filter(plot_data_p2_combined, !is_control)
control_data_p2 <- filter(plot_data_p2_combined, is_control)

p2_unified <- ggplot() +
  # Experimental ponds (Phases I, II, III overlaid, styled by phase)
  stat_ellipse(
    data      = exp_data_p2,
    aes(x = PC1, y = PC2, color = Treatment, linetype = Treatment, group = Treatment),
    type      = "norm",
    level     = 0.95,
    linewidth = 1
  ) +
  geom_point(
    data  = filter(exp_data_p2, is_outside_ellipse),
    aes(x = PC1, y = PC2, color = Treatment, shape = Treatment),
    size  = 2,
    alpha = 0.8
  ) +
  # Control pond (All 3 phases shown with uniform gray55 color, solid line, and circle shape)
  stat_ellipse(
    data      = control_data_p2,
    aes(x = PC1, y = PC2, group = Treatment),
    color     = "gray55",
    linetype  = "solid",
    type      = "norm",
    level     = 0.95,
    linewidth = 1
  ) +
  geom_point(
    data  = filter(control_data_p2, is_outside_ellipse),
    aes(x = PC1, y = PC2),
    color = "gray55",
    shape = 16,
    size  = 2,
    alpha = 0.8
  ) +
  scale_color_manual(values = Treatment_colors) +
  scale_shape_manual(values = Treatment_shapes) +
  scale_linetype_manual(values = Treatment_linetypes) +
  theme_bw() +
  labs(
    x        = paste0("PC1 (", sprintf("%.1f", var_explained[1]), "%)"),
    y        = paste0("PC2 (", sprintf("%.1f", var_explained[2]), "%)"),
    color    = "Treatment",
    shape    = "Treatment",
    linetype = "Treatment"
  ) +
  facet_wrap(~ Site, ncol = 2)

print(p2_unified)
ggsave("Within_Site_OSP_with_Control_PCA_pruned.pdf", plot = p2_unified, width = 8, height = 8, dpi = 300)
ggsave("Within_Site_OSP_with_Control_PCA_pruned.png", plot = p2_unified, width = 8, height = 8, dpi = 300)

loadings <- as_tibble(pca_res$rotation, rownames = "Variable")

cat("\n--- 3C. Top PC1 & PC2 Loadings ---\n")
print(loadings |> arrange(desc(abs(PC1))) |> select(Variable, PC1, PC2), n = Inf)

df_light <- df_all_valid |>
  filter(treatment == "Light")

df_light_pca_z <- df_light |>
  mutate(across(all_of(kept_vars), \(x) as.numeric(scale(x))))

# 3D. Bivariate Normality Check (Mahalanobis Distance vs. Chi-Square Quantiles)
mvn_data <- pca_scores |>
  select(Site, Treatment, PC1, PC2) |>
  drop_na() |>
  group_by(Site, Treatment) |>
  filter(n() >= 10) |>
  arrange(PC1) |>
  mutate(
    mahal_dist = mahalanobis(
      x = cbind(PC1, PC2),
      center = colMeans(cbind(PC1, PC2)),
      cov = cov(cbind(PC1, PC2))
    )
  ) |>
  arrange(mahal_dist) |>
  mutate(chi_sq_quantiles = qchisq(ppoints(n()), df = 2)) |>
  ungroup()

p_qq <- ggplot(mvn_data, aes(x = chi_sq_quantiles, y = mahal_dist)) +
  geom_point(alpha = 0.6, size = 2) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "red", linewidth = 1) +
  facet_grid(Site ~ Treatment) +
  theme_bw() +
  labs(
    title = "Chi-Square Q-Q Plots for Bivariate Normality",
    subtitle = "Points tracking the red dashed line indicate bivariate normality",
    x = "Theoretical Chi-Square Quantiles (df = 2)",
    y = "Squared Mahalanobis Distance"
  )

print(p_qq)
ggsave("Bivariate_Normality_QQ_Plots_pruned.pdf", plot = p_qq, width = 10, height = 20, dpi = 300)

normality_summary <- mvn_data |>
  group_by(Site, Treatment) |>
  summarise(
    n_points = n(),
    p_value_PC1 = shapiro.test(PC1)$p.value,
    p_value_PC2 = shapiro.test(PC2)$p.value,
    outliers_bivariate = sum(1 - pchisq(mahal_dist, df = 2) < 0.05),
    .groups = "drop"
  ) |>
  mutate(
    PC1_Normal = ifelse(p_value_PC1 > 0.05, "Yes", "No"),
    PC2_Normal = ifelse(p_value_PC2 > 0.05, "Yes", "No"),
    Outlier_Percentage = round((outliers_bivariate / n_points) * 100, 1)
  ) |>
  select(Site, Treatment, n_points, PC1_Normal, PC2_Normal, Outlier_Percentage)

cat("\n==========================================\n")
cat("NORMALITY CHECK SUMMARY (Pruned |r| <= 0.80)\n")
cat("==========================================\n")
print(as.data.frame(normality_summary))
cat("==========================================\n")
```
