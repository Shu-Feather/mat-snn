"""
Example 3: Train MAT-SNN for rate-based regression task
Demonstrates gradient-based training with surrogate gradients and BPTT.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from mat_snn.core import (
    MATNeuronParams,
    RecurrentParams,
    MATNeuronCore,
    MATRecurrentCore,
    generate_connectivity,
)
from mat_snn.training import (
    RandomRateDataset,
    get_dataloader,
    RateMSELoss,
    train_model,
)


class MATRateNetwork(nn.Module):
    """
    Trainable MAT network for rate-based tasks.
    
    Architecture:
        Input -> Linear (trainable) -> MAT Recurrent Network -> Linear (trainable) -> Output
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
        
        # Input projection (learnable weights)
        self.input_projection = nn.Linear(n_inputs, n_recurrent_e, bias=False)
        nn.init.normal_(self.input_projection.weight, mean=0, std=0.3)
        
        # Readout layer (learnable weights)
        self.readout = nn.Linear(self.n_recurrent, n_outputs, bias=True)
        nn.init.normal_(self.readout.weight, mean=0, std=0.1)
        nn.init.zeros_(self.readout.bias)
        
        # Create recurrent network
        neuron_core = MATNeuronCore(neuron_params, device=self.device)
        conn = generate_connectivity(recurrent_params, device=self.device, seed=seed)
        
        self.recurrent_network = MATRecurrentCore(
            neuron_core=neuron_core,
            conn=conn,
            params=recurrent_params,
            device=self.device,
        )
        
        # Move to device
        self.to(self.device)
    
    def forward(self, input_rates: torch.Tensor, T_steps: int = 100) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_rates: [batch_size, n_inputs] input firing rates (Hz)
            T_steps: Number of simulation time steps
        
        Returns:
            output_rates: [batch_size, n_outputs] predicted output rates (Hz)
        """
        batch_size = input_rates.shape[0]
        
        # Reset network state
        self.recurrent_network.reset_state(batch_size=batch_size)
        
        # Project input rates to excitatory neuron currents
        # Scale: rate (Hz) -> current (nA)
        input_currents = self.input_projection(input_rates) * 0.05  # Scaling factor
        
        # Prepare external input for all recurrent neurons
        I_ext = torch.zeros(batch_size, self.n_recurrent, device=self.device)
        I_ext[:, :input_currents.shape[1]] = input_currents
        
        # Run recurrent network simulation
        spike_counts = torch.zeros(batch_size, self.n_recurrent, device=self.device)
        
        # Discard initial transient
        discard_steps = T_steps // 5
        
        for t in range(T_steps):
            spikes = self.recurrent_network.step(
                I_ext_E=I_ext,
                I_ext_I=None,
                training=True,  # Use surrogate gradients
            )
            
            # Accumulate spikes after transient
            if t >= discard_steps:
                spike_counts += spikes
        
        # Convert spike counts to rates (Hz)
        recording_steps = T_steps - discard_steps
        recording_time_s = recording_steps * self.dt / 1000.0
        firing_rates = spike_counts / recording_time_s  # [batch_size, n_recurrent]
        
        # Apply readout layer
        output_rates = self.readout(firing_rates)  # [batch_size, n_outputs]
        
        return output_rates


def main():
    print("="*70)
    print("TRAINING MAT-SNN FOR RATE REGRESSION")
    print("="*70)
    
    # ========== Configuration ==========
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Task parameters
    n_inputs = 10
    n_outputs = 5
    n_samples = 500
    
    # Network size
    n_recurrent_e = 80
    n_recurrent_i = 20
    
    # Training parameters
    n_epochs = 50
    batch_size = 32
    learning_rate = 1e-3
    T_steps = 100  # Simulation steps per forward pass
    
    # Random seed
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # ========== Create Dataset ==========
    print("\n[Step 1] Creating dataset...")
    
    dataset = RandomRateDataset(
        n_samples=n_samples,
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        rate_range=(5.0, 40.0),
        task_type='regression',
        seed=seed,
    )
    
    # Split into train/val
    train_size = int(0.8 * n_samples)
    val_size = n_samples - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    train_loader = get_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = get_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"  Train samples: {train_size}")
    print(f"  Val samples: {val_size}")
    print(f"  Input dim: {n_inputs}, Output dim: {n_outputs}")
    
    # ========== Create Network ==========
    print("\n[Step 2] Creating network...")
    
    # Neuron parameters (reduced noise and adaptation for stable training)
    neuron_params = MATNeuronParams(
        tau_m_exc=20.0,
        tau_m_inh=10.0,
        E_L=-70.0,
        R_m=10.0,
        sigma_V=0.2,  # Reduced noise
        tau_E=1.0,
        tau_I=2.0,
        tau_bg=2.0,
        I_ext_exc=0.3,  # Lower baseline
        I_ext_inh=0.2,
        sigma_I_exc=0.05,  # Reduced background noise
        sigma_I_inh=0.05,
        mat_tau=[10.0, 200.0],
        mat_A_exc=[0.8, 0.3],  # Reduced adaptation
        mat_A_inh=[1.5, 0.0],
        omega_exc=-55.0,
        omega_inh=-57.0,
        dt=0.1,
    )
    
    # Recurrent parameters (weaker recurrence for stability)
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
        r_E=0.4,  # Reduced recurrence
        r_I=0.4,
        max_delay_ms=5.0,
    )
    
    # Create model
    model = MATRateNetwork(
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
    print(f"  Network created with {n_params:,} trainable parameters")
    print(f"  Architecture: {n_inputs} -> {n_recurrent_e}E+{n_recurrent_i}I -> {n_outputs}")
    
    # ========== Setup Training ==========
    print("\n[Step 3] Setting up training...")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Loss function
    loss_fn = nn.MSELoss()
    
    # ========== Training Loop ==========
    print("\n[Step 4] Training...")
    print(f"  Epochs: {n_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Simulation steps per forward: {T_steps}")
    print("-" * 70)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_mse': [],
        'val_mse': [],
    }
    
    best_val_loss = float('inf')
    checkpoint_path = 'best_model.pth'
    
    for epoch in range(n_epochs):
        # ===== Training =====
        model.train()
        train_loss_epoch = 0.0
        n_train_batches = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            y_pred = model(X_batch, T_steps=T_steps)
            
            # Compute loss
            loss = loss_fn(y_pred, y_batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update
            optimizer.step()
            
            train_loss_epoch += loss.item()
            n_train_batches += 1
        
        avg_train_loss = train_loss_epoch / n_train_batches
        history['train_loss'].append(avg_train_loss)
        
        # ===== Validation =====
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
        
        # Learning rate scheduling
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_val_loss)
        new_lr = optimizer.param_groups[0]['lr']

        # scheduler.step(avg_val_loss)
        # current_lr = optimizer.param_groups[0]['lr']
        
        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | "
                  f"LR: {new_lr:.6f}")
        
        # Print learning rate change
        if new_lr != old_lr:
            print(f"  → Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, checkpoint_path)
    
    print("-" * 70)
    print(f"Training completed! Best val loss: {best_val_loss:.4f}")
    
    # ========== Evaluation ==========
    print("\n[Step 5] Final evaluation...")
    
    # Load best model
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Evaluate on full validation set
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch, T_steps=150)  # Longer simulation for evaluation
            
            all_predictions.append(y_pred.cpu())
            all_targets.append(y_batch)
    
    predictions = torch.cat(all_predictions, dim=0).numpy()
    targets = torch.cat(all_targets, dim=0).numpy()
    
    # Compute metrics
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    
    # R² score
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - targets.mean(axis=0)) ** 2)
    r2 = 1 - ss_res / ss_tot
    
    print(f"  MSE: {mse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")
    
    # ========== Visualization ==========
    print("\n[Step 6] Creating visualizations...")
    
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Training curves
    ax1 = fig.add_subplot(gs[0, :])
    epochs_range = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs_range, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Predicted vs True (for each output dimension)
    for i in range(min(3, n_outputs)):
        ax = fig.add_subplot(gs[1, i])
        ax.scatter(targets[:, i], predictions[:, i], alpha=0.5, s=20)
        
        # Plot diagonal
        min_val = min(targets[:, i].min(), predictions[:, i].min())
        max_val = max(targets[:, i].max(), predictions[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        
        # Compute correlation for this output
        corr = np.corrcoef(targets[:, i], predictions[:, i])[0, 1]
        
        ax.set_xlabel('True Rate (Hz)')
        ax.set_ylabel('Predicted Rate (Hz)')
        ax.set_title(f'Output {i+1} (r={corr:.3f})')
        ax.grid(alpha=0.3)
    
    # 3. Error distribution
    ax4 = fig.add_subplot(gs[2, 0])
    errors = (predictions - targets).flatten()
    ax4.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    ax4.axvline(0, color='red', linestyle='--', linewidth=2)
    ax4.set_xlabel('Prediction Error (Hz)')
    ax4.set_ylabel('Count')
    ax4.set_title(f'Error Distribution (μ={errors.mean():.2f}, σ={errors.std():.2f})')
    ax4.grid(alpha=0.3)
    
    # 4. Error vs True value
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.scatter(targets.flatten(), errors, alpha=0.3, s=10)
    ax5.axhline(0, color='red', linestyle='--', linewidth=2)
    ax5.set_xlabel('True Rate (Hz)')
    ax5.set_ylabel('Prediction Error (Hz)')
    ax5.set_title('Error vs True Value')
    ax5.grid(alpha=0.3)
    
    # 5. Summary statistics
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.axis('off')
    
    summary_text = f"""
    TRAINING SUMMARY
    {'='*30}
    
    Network:
      Inputs: {n_inputs}
      Recurrent: {n_recurrent_e}E + {n_recurrent_i}I
      Outputs: {n_outputs}
      Parameters: {n_params:,}
    
    Training:
      Epochs: {n_epochs}
      Best Val Loss: {best_val_loss:.4f}
    
    Test Performance:
      MSE: {mse:.4f}
      MAE: {mae:.4f}
      R²: {r2:.4f}
    """
    
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('MAT-SNN Rate Regression Training Results', fontsize=14, y=0.995)
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    print("  Saved results to 'training_results.png'")
    plt.show()
    
    # ========== Test Single Prediction ==========
    print("\n[Step 7] Testing single prediction...")
    
    # Pick a random sample
    test_idx = np.random.randint(0, len(targets))
    test_input = torch.tensor(val_dataset.dataset.X[val_dataset.indices[test_idx]], 
                              device=device).unsqueeze(0)
    test_target = targets[test_idx]
    
    with torch.no_grad():
        test_pred = model(test_input, T_steps=150).cpu().numpy()[0]
    
    print(f"  Input rates: {test_input.cpu().numpy()[0, :5]} ... (showing first 5)")
    print(f"  Target rates: {test_target}")
    print(f"  Predicted rates: {test_pred}")
    print(f"  Error: {np.abs(test_pred - test_target)}")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)


if __name__ == '__main__':
    main()