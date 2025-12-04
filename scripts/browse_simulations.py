"""
Interactive browser for simulation results.
Navigate through simulations with keyboard.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from visualize_simulation import load_simulation_data, create_comprehensive_visualization


class SimulationBrowser:
    """
    Interactive browser for navigating simulation results.
    """
    
    def __init__(self, benchmark_dir: str):
        """
        Args:
            benchmark_dir: Path to benchmark directory
        """
        self.benchmark_dir = Path(benchmark_dir)
        
        # Find all simulation directories
        self.sim_dirs = sorted(self.benchmark_dir.glob('rs_*'))
        
        if len(self.sim_dirs) == 0:
            raise ValueError(f"No simulations found in {benchmark_dir}")
        
        print(f"Found {len(self.sim_dirs)} simulations")
        
        self.current_idx = 0
        self.fig = None
    
    def show_current(self):
        """Display current simulation."""
        sim_dir = self.sim_dirs[self.current_idx]
        
        print(f"\n[{self.current_idx + 1}/{len(self.sim_dirs)}] {sim_dir.name}")
        
        # Load and visualize
        try:
            data = load_simulation_data(str(sim_dir))
            
            if self.fig is not None:
                plt.close(self.fig)
            
            self.fig = create_comprehensive_visualization(data, save_path=None)
            
            # Add navigation instructions
            self.fig.text(0.5, 0.01, 
                         '← Previous | → Next | Q Quit | S Save | Home First | End Last',
                         ha='center', fontsize=10,
                         bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
            
            self.fig.canvas.mpl_connect('key_press_event', self.on_key)
            
            plt.show(block=False)
            plt.pause(0.1)
            
        except Exception as e:
            print(f"Error loading {sim_dir.name}: {e}")
    
    def on_key(self, event):
        """Handle keyboard events."""
        if event.key == 'right':
            # Next simulation
            self.current_idx = min(self.current_idx + 1, len(self.sim_dirs) - 1)
            self.show_current()
        
        elif event.key == 'left':
            # Previous simulation
            self.current_idx = max(self.current_idx - 1, 0)
            self.show_current()
        
        elif event.key == 'home':
            # First simulation
            self.current_idx = 0
            self.show_current()
        
        elif event.key == 'end':
            # Last simulation
            self.current_idx = len(self.sim_dirs) - 1
            self.show_current()
        
        elif event.key == 's':
            # Save current figure
            sim_name = self.sim_dirs[self.current_idx].name
            save_path = f'{sim_name}_visualization.png'
            self.fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to: {save_path}")
        
        elif event.key == 'q':
            # Quit
            plt.close('all')
            sys.exit(0)
    
    def run(self):
        """Start the browser."""
        print("\nInteractive Simulation Browser")
        print("="*70)
        print("Controls:")
        print("  ← / → : Navigate between simulations")
        print("  Home  : Go to first simulation")
        print("  End   : Go to last simulation")
        print("  S     : Save current figure")
        print("  Q     : Quit")
        print("="*70)
        
        self.show_current()
        plt.show()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Interactive browser for simulation results'
    )
    parser.add_argument('benchmark_dir', type=str,
                       help='Benchmark directory')
    
    args = parser.parse_args()
    
    browser = SimulationBrowser(args.benchmark_dir)
    browser.run()


if __name__ == '__main__':
    main()