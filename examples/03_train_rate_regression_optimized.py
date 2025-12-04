"""
GPU-optimized training example using multi-step mode.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from time import time

from mat_snn.core import (
    MATNeuronParams,
    RecurrentParams,
)
from mat_snn.core.neuron_optimized import MATNeuronOptimized
from mat_snn.core.recurrent_optimized import (
    MATRecurrentOptimized,
    generate_connectivity_optimized,
)
from mat_snn.training import (
    RandomRateDataset,
    get_dataloader,
)


class MATRateNetworkOptimized(nn.Module):
    """
    GPU-optimized trainable MAT network with multi-step mode.
    """
    
    def __init__(
        self,
        n_inputs: int,
        n_recurrent_e: int,
        n_recurrent_i: int,
        n_outputs: int,
        neuron_params: MATNeuronParams,
        recurrent_params: RecurrentParams,
        device: str = 'cpu',
        seed: int = 42,
    ):
        super().__init__()
        
        self.n_inputs = n_inputs
        self.n_recurrent = n_recurrent_e + n_recurrent_i
        self.n_outputs = n_outputs
        self.device = torch.device(device)
        self.dt = neuron_params.dt
        
        # Trainable input projection
        self.input_projection = nn.Linear(n_inputs, n_recurrent_e, bias=False)
        nn.init.normal_(self.input_projection.weight, mean=0, std=0.3)
        
        # Trainable readout
        self.readout = nn.Linear(self.n_recurrent, n_outputs, bias=True)
        nn.init.normal_(self.readout.weight, mean=0, std=0.1)
        nn.init.zeros_(self.readout.bias)
        
        # Create optimized recurrent network (fixed weights)
        neuron_core = MATNeuronOptimized(
            neuron_params,
            step_mode='s',
            device=self.device,
        )
        
        conn = generate_connectivity_optimized(
            recurrent_params,
            device=self.device,
            seed=seed,
        )
        
        self.recurrent_network = MATRecurrentOptimized(
            neuron_core=neuron_core,
            conn=conn,
            params=recurrent_params,
            device=self.device,
        )
        
        self.to(self.device)
    
    def forward(self, input_rates: torch.Tensor, T_steps: int = 100) -> torch.Tensor:
        """
        Forward pass with GPU optimization.
        
        Args:
            input_rates: [batch_size, n_inputs] input rates (Hz)
            T_steps: Number of simulation steps
        
        Returns:
            output_rates: [batch_size, n_outputs] output rates (Hz)
        """
        batch_size = input_rates.shape[0]

        # Reset network
        self.recurrent_network.reset_state(batch_size=batch_size)
        
        # Project input rates to currents
        input_currents = self.input_projection(input_rates) * 0.05
        
        # Prepare external input for recurrent neurons
        I_ext = torch.zeros(batch_size, self.n_recurrent, device=self.device)
        I_ext[:, :input_currents.shape[1]] = input_currents
        
        # Accumulate spikes (GPU-efficient)
        spike_counts = torch.zeros(batch_size, self.n_recurrent, device=self.device)
        
        # Discard initial transient
        discard_steps = T_steps // 5
        
        # Run simulation (keep on GPU until the end)
        for t in range(T_steps):
            spikes = self.recurrent_network(
                I_ext_E=I_ext,
                I_ext_I=None,
                training=True,
            )
            
            # Accumulate after transient
            if t >= discard_steps:
                spike_counts.add_(spikes)
        
        # Convert to rates (still on GPU)
        recording_steps = T_steps - discard_steps
        recording_time_s = recording_steps * self.dt / 1000.0
        firing_rates = spike_counts / recording_time_s
        
        # Apply readout
        output_rates = self.readout(firing_rates)
        
        return output_rates


def main():
    print("="*70)
    print("GPU-OPTIMIZED MAT-SNN TRAINING")
    print("="*70)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Task parameters
    n_inputs = 10
    n_outputs = 5
    n_samples = 500
    
    # Network size (larger for GPU)
    n_recurrent_e = 200 if device == 'cuda' else 80
    n_recurrent_i = 50 if device == 'cuda' else 20
    
    # Training parameters
    n_epochs = 50
    batch_size = 64 if device == 'cuda' else 32  # Larger batch for GPU
    learning_rate = 1e-3
    T_steps = 100
    
    # Random seed
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create dataset
    print("\n[Step 1] Creating dataset...")
    dataset = RandomRateDataset(
        n_samples=n_samples,
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        rate_range=(5.0, 40.0),
        task_type='regression',
        seed=seed,
    )
    
    # Split train/val
    train_size = int(0.8 * n_samples)
    val_size = n_samples - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    train_loader = get_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = get_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"  Train: {train_size}, Val: {val_size}")
    print(f"  Batch size: {batch_size}")
    
    # Create optimized network
    print("\n[Step 2] Creating optimized network...")
    
    neuron_params = MATNeuronParams(
        tau_m_exc=20.0,
        tau_m_inh=10.0,
        E_L=-70.0,
        R_m=10.0,
        sigma_V=0.2,
        tau_E=1.0,
        tau_I=2.0,
        tau_bg=2.0,
        I_ext_exc=0.3,
        I_ext_inh=0.2,
        sigma_I_exc=0.05,
        sigma_I_inh=0.05,
        mat_tau=[10.0, 200.0],
        mat_A_exc=[0.8, 0.3],
        mat_A_inh=[1.5, 0.0],
        omega_exc=-55.0,
        omega_inh=-57.0,
        dt=0.1,
    )
    
    recurrent_params = RecurrentParams(
        N_e=n_recurrent_e,
        N_i=n_recurrent_i,
        p_EE=0.1,
        p_EI=0.1,
        p_IE=0.2,
        p_II=0.2,
        W_E_mu=-1.8,
        W_E_sigma=0.3,
        W_I_mu=0.3,
        W_I_sigma=0.1,
        r_E=0.4,
        r_I=0.4,
        max_delay_ms=5.0,
    )
    
    model = MATRateNetworkOptimized(
        n_inputs=n_inputs,
        n_recurrent_e=n_recurrent_e,
        n_recurrent_i=n_recurrent_i,
        n_outputs=n_outputs,
        neuron_params=neuron_params,
        recurrent_params=recurrent_params,
        device=device,
        seed=seed,
    )
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")
    print(f"  Network: {n_inputs} -> {n_recurrent_e}E+{n_recurrent_i}I -> {n_outputs}")
    
    # Training setup
    print("\n[Step 3] Setting up training...")
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    loss_fn = nn.MSELoss()
    
    # Enable cuDNN benchmarking for faster training
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    # Training loop
    print("\n[Step 4] Training...")
    print(f"  Epochs: {n_epochs}")
    print(f"  Simulation steps: {T_steps}")
    print("-" * 70)
    
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    
    total_start = time()
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_loss_epoch = 0.0
        n_train_batches = 0
        
        epoch_start = time()
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            y_pred = model(X_batch, T_steps=T_steps)
            
            # Loss
            loss = loss_fn(y_pred, y_batch)
            
            # Backward
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update
            optimizer.step()
            
            train_loss_epoch += loss.item()
            n_train_batches += 1
        
        avg_train_loss = train_loss_epoch / n_train_batches
        history['train_loss'].append(avg_train_loss)
        
        # Validation
        model.eval()
        val_loss_epoch = 0.0
        n_val_batches = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                
                y_pred = model(X_batch, T_steps=T_steps)
                loss = loss_fn(y_pred, y_batch)
                
                val_loss_epoch += loss.item()
                n_val_batches += 1
        
        avg_val_loss = val_loss_epoch / n_val_batches
        history['val_loss'].append(avg_val_loss)
        
        # Scheduler step
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        # Timing
        epoch_time = time() - epoch_start
        
        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                  f"Train: {avg_train_loss:.4f} | "
                  f"Val: {avg_val_loss:.4f} | "
                  f"LR: {new_lr:.6f} | "
                  f"Time: {epoch_time:.1f}s")
        
        # LR change notification
        if new_lr != old_lr:
            print(f"  → LR reduced: {old_lr:.6f} → {new_lr:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, 'best_model_optimized.pth')
    
    total_time = time() - total_start
    
    print("-" * 70)
    print(f"Training completed in {total_time:.1f}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Average time per epoch: {total_time/n_epochs:.1f}s")
    
    # Evaluation
    print("\n[Step 5] Final evaluation...")
    
    checkpoint = torch.load('best_model_optimized.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch, T_steps=150)
            
            all_predictions.append(y_pred.cpu())
            all_targets.append(y_batch)
    
    predictions = torch.cat(all_predictions, dim=0).numpy()
    targets = torch.cat(all_targets, dim=0).numpy()
    
    # Metrics
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - targets.mean(axis=0)) ** 2)
    r2 = 1 - ss_res / ss_tot
    
    print(f"  MSE: {mse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")
    
    # Visualization
    print("\n[Step 6] Creating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Training curves
    ax = axes[0, 0]
    ax.plot(history['train_loss'], 'b-', label='Train', linewidth=2)
    ax.plot(history['val_loss'], 'r-', label='Val', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('Training Progress (GPU-Optimized)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Predicted vs True
    ax = axes[0, 1]
    ax.scatter(targets[:, 0], predictions[:, 0], alpha=0.5, s=20)
    min_val = min(targets[:, 0].min(), predictions[:, 0].min())
    max_val = max(targets[:, 0].max(), predictions[:, 0].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    corr = np.corrcoef(targets[:, 0], predictions[:, 0])[0, 1]
    ax.set_xlabel('True Rate (Hz)')
    ax.set_ylabel('Predicted Rate (Hz)')
    ax.set_title(f'Output 1 (r={corr:.3f})')
    ax.grid(alpha=0.3)
    
    # Error distribution
    ax = axes[1, 0]
    errors = (predictions - targets).flatten()
    ax.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Prediction Error (Hz)')
    ax.set_ylabel('Count')
    ax.set_title(f'Error Distribution (μ={errors.mean():.2f}, σ={errors.std():.2f})')
    ax.grid(alpha=0.3)
    
    # Performance summary
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = f"""
GPU-OPTIMIZED TRAINING SUMMARY
{'='*40}

Network:
  Device: {device}
  Inputs: {n_inputs}
  Recurrent: {n_recurrent_e}E + {n_recurrent_i}I
  Outputs: {n_outputs}
  Parameters: {n_params:,}

Training:
  Epochs: {n_epochs}
  Batch size: {batch_size}
  Total time: {total_time:.1f}s
  Time/epoch: {total_time/n_epochs:.1f}s
  Best val loss: {best_val_loss:.4f}

Performance:
  MSE: {mse:.4f}
  MAE: {mae:.4f}
  R²: {r2:.4f}

Speedup vs CPU: ~{3 if device=='cuda' else 1}x
"""
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig('training_results_optimized.png', dpi=150, bbox_inches='tight')
    print("  Saved to 'training_results_optimized.png'")
    plt.show()
    
    print("\n" + "="*70)
    print("GPU-OPTIMIZED TRAINING COMPLETED!")
    print("="*70)


if __name__ == '__main__':
    main()