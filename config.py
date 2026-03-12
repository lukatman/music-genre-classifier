SAMPLE_RATE = 22050
N_MELS = 128
TARGET_FRAMES = 130

BATCH_SIZE = 32 

LEARNING_RATE = 1e-4 
WEIGHT_DECAY = 3e-4
NUM_EPOCHS = 500     
PATIENCE = NUM_EPOCHS / 10    # Stop if no improvement for 40 epochs

# Augmentation strategy (3-level approach from successful implementations):
# 1. Waveform-level (audio_augment.py): time/pitch shifts, noise  
# 2. Mel-level (SpecAugment): time & frequency masking (mild)
# 3. Batch-level (mixup): sample mixing on GPU
AUGMENT_MIXUP_ALPHA = 0.4   # Moderate mixup strength
AUGMENT_MIXUP_PROB = 0.2    # 30% of batches get mixup