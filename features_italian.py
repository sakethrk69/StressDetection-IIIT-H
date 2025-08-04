import os, json, torch, torchaudio
import torch.nn.functional as F
from transformers import WavLMModel, HubertModel, Wav2Vec2FeatureExtractor
from torchaudio.transforms import Resample, MelSpectrogram
from torch.utils.data import Dataset, DataLoader  # Included for completeness
import numpy as np
from tqdm import tqdm
from pathlib import Path
import soundfile as sf  # Included for completeness

# --- GLOBAL CONFIGURATION ---
TARGET_SR = 16000
SEGMENT_LEN_S = 3  # Length of audio chunks for processing
SEGMENT_LEN = int(SEGMENT_LEN_S * TARGET_SR)
BATCH_SIZE = 1  # For model inference batching within a chunk

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- GLOBAL OUTPUT DIRECTORY STRUCTURE (Adjusted) ---
MAIN_PROJECT_ROOT = "C:/Users/saket/PycharmProjects/PythonProject1/"  # <--- ADJUSTED
# Define a specific master JSON path for Italian data for this script.
ITALIAN_MASTER_JSON_PATH = os.path.join(MAIN_PROJECT_ROOT, 'italian_features_metadata.json')  # <--- ADJUSTED

# No longer create a top-level 'task_output' directory here.

# --- SECTION 1: MODEL LOADING ---
print("Loading pre-trained models (WavLM, HuBERT, MelSpectrogram)...")
wavlm_model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(DEVICE)
hubert_model = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(DEVICE)
feature_extractor_hf = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")

mel_spectrogram_transform = MelSpectrogram(
    sample_rate=TARGET_SR,
    n_fft=400,
    hop_length=160,  # Corresponds to 10ms hop at 16kHz
    n_mels=80
).to(DEVICE)

wavlm_model.eval()
hubert_model.eval()
print("Models loaded successfully.")


# --- SECTION 2: FEATURE EXTRACTION FUNCTION (for a single audio file) ---
# This function is identical across all language scripts.
def extract_all_features_for_file(audio_path, dataset_specific_output_root):
    audio_filename_stem = Path(audio_path).stem

    mel_sub_dir = os.path.join(dataset_specific_output_root, 'mel_spectrogram_features')
    hubert_sub_dir = os.path.join(dataset_specific_output_root, 'hubert_features')
    wavlm_sub_dir = os.path.join(dataset_specific_output_root, 'wavlm_features')

    os.makedirs(mel_sub_dir, exist_ok=True)
    os.makedirs(hubert_sub_dir, exist_ok=True)
    os.makedirs(wavlm_sub_dir, exist_ok=True)

    mel_path = os.path.join(mel_sub_dir, f"{audio_filename_stem}_mel.npy")
    hubert_path = os.path.join(hubert_sub_dir, f"{audio_filename_stem}_hubert.npy")
    wavlm_path = os.path.join(wavlm_sub_dir, f"{audio_filename_stem}_wavlm.npy")

    # Check if features already exist to avoid re-computation (optimization)
    if os.path.exists(mel_path) and os.path.exists(hubert_path) and os.path.exists(wavlm_path):
        print(f"  Features for {audio_filename_stem} already extracted. Loading paths.")
        return {
            "mel_spectrogram": mel_path,
            "hubert_features": hubert_path,
            "wavlm_features": wavlm_path
        }

    try:
        waveform, sr = torchaudio.load(audio_path)
        if waveform.shape[0] > 1: waveform = waveform.mean(0, keepdim=True)  # Convert stereo to mono
        if sr != TARGET_SR: waveform = Resample(orig_freq=sr, new_freq=TARGET_SR)(waveform)  # Resample if needed
        waveform = waveform.squeeze(0)  # Remove channel dimension (e.g., from (1, samples) to (samples,))
    except Exception as e:
        print(f"Error loading/preprocessing {audio_path}: {e}")
        return None

    all_mel_frame_features = []
    all_hubert_frame_features = []
    all_wavlm_frame_features = []

    for i in range(0, len(waveform), SEGMENT_LEN):
        chunk = waveform[i: i + SEGMENT_LEN]
        if len(chunk) == 0: continue

        if len(chunk) < SEGMENT_LEN:
            chunk = F.pad(chunk, (0, SEGMENT_LEN - len(chunk)))

        chunk_input_tensor = chunk.unsqueeze(0).to(DEVICE)

        with torch.no_grad():  # Disable gradient calculation for inference/feature extraction
            # --- Mel Spectrogram Features Extraction ---
            mel_spec = mel_spectrogram_transform(chunk_input_tensor)
            all_mel_frame_features.append(mel_spec.cpu().numpy().squeeze(0).T)

            # --- HuBERT Features Extraction ---
            hubert_input_values_np = chunk_input_tensor.squeeze(0).cpu().numpy()
            hubert_processed_inputs = feature_extractor_hf(hubert_input_values_np, sampling_rate=TARGET_SR,
                                                           return_tensors="pt").input_values.to(DEVICE)
            hubert_outputs = hubert_model(hubert_processed_inputs)
            hubert_frame_embeddings = hubert_outputs.last_hidden_state.squeeze(0).cpu().numpy()
            all_hubert_frame_features.append(hubert_frame_embeddings)

            # --- WavLM Features Extraction ---
            wavlm_input_values_np = chunk_input_tensor.squeeze(0).cpu().numpy()
            wavlm_processed_inputs = feature_extractor_hf(wavlm_input_values_np, sampling_rate=TARGET_SR,
                                                          return_tensors="pt").input_values.to(DEVICE)
            wavlm_outputs = wavlm_model(wavlm_processed_inputs)
            wavlm_frame_embeddings = wavlm_outputs.last_hidden_state.squeeze(0).cpu().numpy()
            all_wavlm_frame_features.append(wavlm_frame_embeddings)

    final_mel_features = np.concatenate(all_mel_frame_features, axis=0) if all_mel_frame_features else np.array([])
    final_hubert_features = np.concatenate(all_hubert_frame_features,
                                           axis=0) if all_hubert_frame_features else np.array([])
    final_wavlm_features = np.concatenate(all_wavlm_frame_features, axis=0) if all_wavlm_frame_features else np.array(
        [])

    print(f"  {audio_filename_stem}: Final Mel Spectrogram shape: {final_mel_features.shape}")
    print(f"  {audio_filename_stem}: Final HuBERT features shape: {final_hubert_features.shape}")
    print(f"  {audio_filename_stem}: Final WavLM features shape: {final_wavlm_features.shape}")

    np.save(mel_path, final_mel_features)
    np.save(hubert_path, final_hubert_features)
    np.save(wavlm_path, final_wavlm_features)

    return {
        "mel_spectrogram": mel_path,
        "hubert_features": hubert_path,
        "wavlm_features": wavlm_path
    }


# --- SECTION 3: DEDICATED ITALIAN DATASET PROCESSING WRAPPER ---
# This function scans the Italian audio directory for files and processes them.
def process_italian_dataset(dataset_name, dataset_source_path, max_files=None):
    print(f"\n--- Processing Dataset: {dataset_name} ---")

    # Output directory for this dataset will be directly in MAIN_PROJECT_ROOT
    dataset_physical_output_root = os.path.join(MAIN_PROJECT_ROOT, dataset_name)
    os.makedirs(dataset_physical_output_root, exist_ok=True)
    print(f"Output for '{dataset_name}' will be saved in: {dataset_physical_output_root}")

    dataset_specific_audio_metadata = []
    audio_files_to_process = []

    # Italian dataset typically has files directly under source_path or in simple subfolders.
    # We will scan the directory for WAV/MP3 files.
    print(f"Scanning directory {dataset_source_path} for audio files...")
    for root, _, files in os.walk(dataset_source_path):
        for file in files:
            if file.lower().endswith(('.wav', '.mp3')):
                audio_full_path = os.path.join(root, file)
                # Fixed language code for Italian
                audio_files_to_process.append(
                    {'path': audio_full_path, 'audio_name': Path(audio_full_path).stem, 'language': "it"})

    if max_files is not None:
        print(f"Limiting processing to the first {max_files} files for this dataset.")
        audio_files_to_process = audio_files_to_process[:max_files]

    # Process scanned audio files
    for audio_info in tqdm(audio_files_to_process, desc=f"Extracting features for {dataset_name}"):
        file_path = audio_info['path']
        audio_name_stem = audio_info['audio_name']
        language = audio_info['language']

        features_paths = extract_all_features_for_file(file_path, dataset_physical_output_root)

        if features_paths:
            entry = {
                "audio_name_stem": audio_name_stem,
                "original_path": file_path,
                "language": language,
                "dataset_name": dataset_name,
                "feature_paths": features_paths
            }
            dataset_specific_audio_metadata.append(entry)
        else:
            print(f"Skipping metadata for {file_path} due to extraction error.")

    print(
        f"   Features for '{dataset_name}' are being saved to their respective subfolders within '{dataset_physical_output_root}'.")
    return dataset_specific_audio_metadata


# --- SECTION 4: MASTER JSON CONSOLIDATION (Robust Version) ---
def consolidate_master_json(all_datasets_metadata_list, master_json_path):
    print("\n--- Consolidating Master Features Metadata JSON ---")

    existing_data = []
    if os.path.exists(master_json_path) and os.stat(master_json_path).st_size > 0:
        try:
            with open(master_json_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
            if not isinstance(existing_data, list):
                print(f"Warning: {master_json_path} content is not a list. Starting a new JSON.")
                existing_data = []
        except json.JSONDecodeError as e:
            print(f"Warning: {master_json_path} is corrupted or incomplete ({e}). Starting a new JSON.")
            existing_data = []
        except Exception as e:
            print(f"An unexpected error occurred reading {master_json_path}: {e}. Starting a new JSON.")
            existing_data = []

    existing_data.extend(all_datasets_metadata_list)

    with open(master_json_path, 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, indent=4,
                  ensure_ascii=False)  # ensure_ascii=False for proper handling of non-ASCII chars

    print(f"✅ Master metadata consolidated and saved to: {master_json_path}")


# --- MAIN EXECUTION BLOCK (for Italian Dataset Feature Extraction) ---
if __name__ == "__main__":
    # 1. Ensure all libraries are installed.

    # 2. DEFINE THE LOCAL PATHS TO YOUR ITALIAN DATASET.
    ITALIAN_DATASET_SOURCE_PATH = "C:/Users/saket/PycharmProjects/PythonProject1/ITA/"  # <--- !!! ADJUST THIS PATH !!!

    print("\n--- Starting Feature Extraction for Italian Dataset ---")

    current_run_metadata_list = []

    current_run_metadata_list.extend(
        process_italian_dataset(  # Using the dedicated Italian processing wrapper
            "Italian_Combined",
            ITALIAN_DATASET_SOURCE_PATH,
            max_files=None  # Set to a number for testing (e.g., 100)
        )
    )

    consolidate_master_json(current_run_metadata_list, ITALIAN_MASTER_JSON_PATH)

    print("\n--- Feature extraction for Italian dataset completed ---")
    print("   Features are organized in subfolders within your main project directory.")