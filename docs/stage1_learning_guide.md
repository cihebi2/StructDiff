# StructDiff Stage 1 Training Learning Guide

## Learning Objectives

Master the implementation details of StructDiff Stage 1 training, including:
- Denoiser training mechanism
- Diffusion process implementation  
- Loss calculation logic
- Training optimization strategies

## Core Concepts

### Stage 1 Training Goal
**Fix ESM encoder, train denoiser only** - Learn to predict and remove noise from noisy embeddings.

### CPL-Diff Inspired Separated Training
Based on CPL-Diff paper's two-stage training strategy:
1. **Stage 1**: Fix sequence encoder, train denoiser
2. **Stage 2**: Fix denoiser, train sequence decoder

## Recommended Learning Order

### Step 1: Understanding Training Entry (1 hour)
**File**: `scripts/train_separated.py`

**Key Code Locations**:
- Lines 383-390: Stage 1 training entry point
- Lines 45-97: Command line argument parsing
- Lines 354-378: Training component creation

**Learning Points**:
- Configuration file loading and parameter override mechanism
- Device setup and GPU resource allocation
- Model, data loader, training manager creation flow

### Step 2: Training Manager Analysis (2 hours)
**File**: `structdiff/training/separated_training.py`

**Core Methods Deep Dive**:

#### Training Component Preparation (`prepare_stage1_components`)
```python
# Location: Lines 152-184
def prepare_stage1_components(self):
    # 1. Freeze sequence encoder
    for param in self.model.sequence_encoder.parameters():
        param.requires_grad = False
    
    # 2. Collect trainable parameters (denoiser + structure encoder)
    trainable_params = []
    for name, param in self.model.named_parameters():
        if 'sequence_encoder' not in name:
            param.requires_grad = True
            trainable_params.append(param)
```

#### Complete Training Loop (`train_stage1`)
```python
# Location: Lines 531-666
def train_stage1(self, train_loader, val_loader=None):
    # Training loop includes:
    # - Epoch loop
    # - Batch processing
    # - Validation and evaluation
    # - Checkpoint saving
    # - Learning rate scheduling
```

#### Single Training Step Details (`stage1_training_step`)
```python
# Location: Lines 223-324
def stage1_training_step(self, batch, model, optimizer):
    # Data flow:
    # Sequence → ESM encoding(fixed) → Add noise → Denoise prediction → Loss calculation
```

### Step 3: Understanding Model Architecture (1.5 hours)
**File**: `structdiff/models/structdiff.py`

**Core Components**:
1. **Sequence Encoder** (Lines 82-114): ESM-2 model initialization
2. **Structure Encoder** (Lines 36-38): Multi-scale structure feature extraction
3. **Denoiser** (Lines 40-45): Core denoising network
4. **Sequence Decoder** (Lines 116-141): Used during generation

**Data Flow** (Lines 156-243):
```
Input Sequence → ESM Encoding → Position Encoding → Structure Feature Fusion → Denoising → Output
```

### Step 4: Deep Dive into Diffusion Process (1 hour)  
**File**: `structdiff/diffusion/gaussian_diffusion.py`

**Core Mathematical Principles**:
```python
# Forward diffusion q(x_t | x_0) - Lines 62-98
def q_sample(self, x_start, t, noise=None):
    # x_t = √(α̅_t) * x_0 + √(1-α̅_t) * ε
    return (sqrt_alphas_cumprod_t * x_start + 
            sqrt_one_minus_alphas_cumprod_t * noise)
```

**Noise Scheduling Strategies** (`structdiff/diffusion/noise_schedule.py`):
- **sqrt schedule** (Lines 43-45): Default schedule used in config
- **cosine schedule** (Lines 27-41): Proposed by Nichol & Dhariwal
- **alphafold3 schedule** (Lines 47-64): Suitable for protein sequences

### Step 5: Analyzing Denoiser Network (1.5 hours)
**File**: `structdiff/models/denoise.py`

**Network Architecture** (`StructureAwareDenoiser`, Lines 24-99):
```python
# Core components
self.seq_input_proj      # Sequence input projection
self.time_embedding      # Timestep embedding
self.condition_embedding # Condition embedding
self.blocks             # 8 denoising blocks
self.output_proj        # Output projection
```

**Denoising Block Structure** (`DenoisingBlock`, Lines 300-376):
```python
# Each block contains:
- Self-attention (MultiHeadSelfAttention)
- Cross-attention (CrossModalAttention) - optional
- Feed-forward network (FeedForward)
- AF3-style conditional layer normalization
```

## Key Technical Details

### 1. Parameter Freezing Strategy
```python
# separated_training.py:154-165
# Strategy: Freeze ESM encoder, train denoiser only
for param in self.model.sequence_encoder.parameters():
    param.requires_grad = False

# Only optimize non-encoder parameters
trainable_params = []
for name, param in self.model.named_parameters():
    if 'sequence_encoder' not in name:
        trainable_params.append(param)
```

### 2. Diffusion Training Objective
```python
# separated_training.py:295-296  
# Training objective: predict added noise
loss = F.mse_loss(predicted_noise, noise)
```

### 3. Mixed Precision Training
```python
# separated_training.py:300-309
if self.config.use_amp:
    scaler = GradScaler()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    scaler.step(optimizer)
    scaler.update()
```

### 4. EMA Mechanism
```python
# separated_training.py:317-319
# Exponential moving average improves training stability
if self.ema is not None:
    self.ema.update()
```

## Complete Data Flow Diagram

```
[Input Data]
   ↓
Input Sequence (batch['sequences'])
   ↓
ESM-2 Sequence Encoder (fixed parameters, no_grad)
   ↓  
Sequence Embeddings (seq_embeddings)
   ↓
Random Timestep + Noise Addition (diffusion.q_sample)
   ↓
Noisy Embeddings (noisy_embeddings)
   ↓                               Structure Features (optional)
Denoiser Network (StructureAwareDenoiser)  ←──────┘
   ↓
Predicted Noise (predicted_noise)
   ↓
MSE Loss Calculation vs True Noise
   ↓
Backpropagation (only update denoiser parameters)
```

## Configuration File Analysis

### Core Configuration Items (`configs/separated_training_production.yaml`)
```yaml
# Stage 1 training configuration
separated_training:
  stage1:
    epochs: 200              # Training epochs
    batch_size: 2           # Batch size
    learning_rate: 1e-4     # Learning rate
    warmup_steps: 500       # Warmup steps
    gradient_clip: 1.0      # Gradient clipping

# Denoiser configuration  
denoiser:
    hidden_dim: 320         # Hidden dimension
    num_layers: 8           # Number of layers
    num_heads: 8            # Attention heads
    use_cross_attention: true # Enable cross attention

# Diffusion process configuration
diffusion:
  num_timesteps: 1000       # Number of timesteps
  noise_schedule: "sqrt"    # Noise schedule
  beta_start: 0.0001       # Starting beta value
  beta_end: 0.02           # Ending beta value
```

## Practical Running

### Starting Training
```bash
# Using training script
bash start_stage1_training.sh

# Or direct python call
python scripts/train_separated.py \
    --config configs/separated_training_production.yaml \
    --stage 1 \
    --use-amp \
    --use-length-control \
    --use-cfg
```

### Key Log Observations
- **Loss curve**: Monitor MSE loss decline trend
- **Learning rate changes**: Cosine annealing scheduler's learning rate changes
- **Memory usage**: Memory optimization effects of AMP and gradient accumulation
- **Validation results**: Regular validation loss changes

## Learning Checkpoints

### Understanding Self-Assessment
- [ ] Can explain why ESM encoder needs to be frozen?
- [ ] Understand forward and reverse processes of diffusion?
- [ ] Know the specific network structure of the denoiser?
- [ ] Understand the role of CFG (Classifier-Free Guidance)?
- [ ] Understand the role of EMA in training?

### Deep Thinking Questions
1. Why use sqrt noise schedule instead of linear?
2. How does cross-attention fuse structure information?
3. Advantages of separated training vs end-to-end training?
4. What are the convergence criteria for Stage 1 training?

## Related Literature

1. **CPL-Diff**: "CPL-Diff: Classification-guided Peptide Language Diffusion for Peptide Design"
2. **DDPM**: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
3. **ESM-2**: "Language models of protein sequences at the scale of evolution" (Lin et al., 2022)
4. **AlphaFold3**: "Accurate structure prediction of biomolecular interactions" (Abramson et al., 2024)

## Common Problem Troubleshooting

### Training Issues
- **Out of memory**: Reduce batch_size, enable gradient accumulation
- **Loss not converging**: Check learning rate settings, verify data quality
- **NaN loss**: Check gradient clipping settings, lower learning rate

### Configuration Issues  
- **Device errors**: Confirm CUDA environment and GPU availability
- **Path errors**: Check data paths and output directory settings
- **Version compatibility**: Confirm PyTorch and transformers versions

## Practical Training Example Analysis

### Training Log Interpretation
From your training logs:
```
2025-08-15 10:58:32,764 - structdiff.models.structdiff - INFO - Initialized StructDiff with 33,562,435 parameters
```

This indicates the model contains approximately 33.5 million parameters, where:
- ESM-2 encoder: ~28 million parameters (frozen)
- Denoiser network: ~5 million parameters (trainable)
- Structure encoder: ~600k parameters (trainable)

### Common Error Analysis
If you encounter "Missing key noise" error, it's usually because:
1. Data loader's returned batch lacks noise field
2. Noise generation failure in diffusion process
3. Missing related settings in configuration file

## Learning Validation

After completing the study, you should be able to:

1. **Draw data flow diagrams**: Complete flow from input sequence to loss calculation
2. **Explain key parameters**: Role of learning rate, gradient clipping, timesteps, etc.
3. **Debug training issues**: Understand causes and solutions for common errors
4. **Optimize training configuration**: Adjust batch size and learning rate based on hardware resources

Through this learning guide, you should be able to comprehensively understand the implementation mechanism of StructDiff Stage 1 training, laying a solid foundation for in-depth research and model improvement.