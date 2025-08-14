"""
Main enhanced bike sharing system - Working version.
"""

import os
import sys
import argparse
import json
import logging
from datetime import datetime
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import our modules
try:
    from gnn_integration import GNNPredictor, HeatmapGenerator
    from enhanced_environment import GNNIntegratedBikeSharingEnv
    from enhanced_training import train_enhanced_agent_with_gnn
    from evaluation_visualization import run_full_evaluation, EnhancedVisualization
    modules_loaded = True
except ImportError as e:
    logger.warning(f"Some modules could not be imported: {e}")
    modules_loaded = False

class EnhancedBikeSharingSystem:
    """Main system class."""
    
    def __init__(self, config_path=None):
        """Initialize system."""
        self.config = self._load_config(config_path)
        self.gnn_predictor = None
        self.env = None
        self.results = {}
        
        logger.info("=" * 60)
        logger.info("Enhanced Bike Sharing System Initialized")
        logger.info("=" * 60)
        logger.info(f"Mode: {'Full' if modules_loaded else 'Demo'}")
    
    def _load_config(self, config_path):
        """Load configuration."""
        default_config = {
            'gnn': {
                'use_gnn': True,
                'model_path': 'best_trips_count_model.pth'
            },
            'training': {
                'num_stations': 100,
                'timesteps': 100000,
                'use_cnn': True,
                'use_gnn': True,
                'learning_rate': 0.0001
            },
            'evaluation': {
                'n_episodes': 10
            },
            'system': {
                'output_dir': f"enhanced_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'seed': 42
            }
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    user_config = json.load(f)
                for key in user_config:
                    if key in default_config:
                        default_config[key].update(user_config[key])
            except Exception as e:
                logger.warning(f"Could not load config: {e}")
        
        return default_config
    
    def setup_gnn(self):
        """Setup GNN predictor."""
        logger.info("Setting up GNN predictor...")
        
        if not modules_loaded:
            logger.warning("Modules not fully loaded - using demo mode")
            return False
        
        try:
            self.gnn_predictor = GNNPredictor(
                model_path=self.config['gnn']['model_path']
            )
            logger.info("✓ GNN predictor initialized")
            return True
        except Exception as e:
            logger.warning(f"GNN setup failed: {e}")
            return False
    
    def setup_environment(self):
        """Setup environment."""
        logger.info("Setting up environment...")
        
        if not modules_loaded:
            logger.warning("Using demo environment")
            return False
        
        try:
            self.env = GNNIntegratedBikeSharingEnv(
                n_stations=self.config['training']['num_stations'],
                use_gnn=self.config['gnn']['use_gnn']
            )
            logger.info(f"✓ Environment created with {self.config['training']['num_stations']} stations")
            return True
        except Exception as e:
            logger.error(f"Environment setup failed: {e}")
            return False
    
    def train(self):
        """Train the agent."""
        logger.info("\nStarting Enhanced Training...")
        logger.info("-" * 40)
        
        if not self.setup_environment():
            logger.error("Environment setup failed")
            return False
        
        output_dir = self.config['system']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # Run training
            model, metrics = train_enhanced_agent_with_gnn(
                n_stations=self.config['training']['num_stations'],
                total_timesteps=self.config['training']['timesteps'],
                output_dir=output_dir,
                use_gnn=self.config['training']['use_gnn'],
                use_cnn=self.config['training']['use_cnn']
            )
            
            self.results['training'] = metrics
            
            # Save results
            results_file = os.path.join(output_dir, 'training_results.json')
            with open(results_file, 'w') as f:
                json.dump(metrics, f, indent=2)
            
            logger.info(f"\n✓ Training completed!")
            logger.info(f"  Mean reward: {metrics.get('mean_reward', 'N/A'):.2f}")
            logger.info(f"  Success rate: {metrics.get('success_rate_eval', 'N/A'):.1f}%")
            if self.config['training']['use_gnn']:
                logger.info(f"  GNN alignment: {metrics.get('gnn_alignment', 'N/A'):.3f}")
            logger.info(f"  Results saved to: {output_dir}")
            
            return True
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return False
    
    def evaluate(self):
        """Evaluate the model."""
        logger.info("\nStarting Evaluation...")
        logger.info("-" * 40)
        
        if not self.env:
            self.setup_environment()
        
        output_dir = os.path.join(self.config['system']['output_dir'], 'evaluation')
        
        try:
            eval_results, comparison, temporal = run_full_evaluation(
                model_path="model.zip",  # Placeholder
                env=self.env,
                gnn_predictor=self.gnn_predictor,
                output_dir=output_dir
            )
            
            self.results['evaluation'] = eval_results
            
            logger.info(f"\n✓ Evaluation completed!")
            logger.info(f"  Average reward: {eval_results.get('avg_reward', 'N/A'):.2f}")
            logger.info(f"  Success rate: {eval_results.get('avg_success_rate', 'N/A'):.1f}%")
            
            # Create report
            report_path = os.path.join(output_dir, 'report.txt')
            EnhancedVisualization.create_comprehensive_report(
                eval_results, comparison, save_path=report_path
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return False
    
    def run_complete_pipeline(self):
        """Run complete pipeline."""
        print("\n" + "=" * 60)
        print("ENHANCED BIKE SHARING SYSTEM - COMPLETE PIPELINE")
        print("=" * 60)
        print(f"Configuration: GNN={self.config['gnn']['use_gnn']}, "
              f"CNN={self.config['training']['use_cnn']}, "
              f"Stations={self.config['training']['num_stations']}")
        print("=" * 60)
        
        # Step 1: Setup GNN
        print("\n[Step 1/3] Setting up GNN predictor...")
        gnn_ready = self.setup_gnn()
        if not gnn_ready:
            print("  ⚠ GNN not available - using baseline mode")
        else:
            print("  ✓ GNN predictor ready")
        
        # Step 2: Train
        print("\n[Step 2/3] Training enhanced agent...")
        train_success = self.train()
        if not train_success:
            print("  ✗ Training failed")
            return False
        
        # Step 3: Evaluate
        print("\n[Step 3/3] Evaluating performance...")
        eval_success = self.evaluate()
        
        # Summary
        print("\n" + "=" * 60)
        print("PIPELINE SUMMARY")
        print("=" * 60)
        
        if 'training' in self.results:
            metrics = self.results['training']
            print(f"Training Results:")
            print(f"  - Success Rate: {metrics.get('success_rate_eval', 'N/A'):.1f}%")
            print(f"  - Mean Reward: {metrics.get('mean_reward', 'N/A'):.2f}")
            if gnn_ready:
                print(f"  - GNN Alignment: {metrics.get('gnn_alignment', 'N/A'):.3f}")
        
        if 'evaluation' in self.results:
            eval_metrics = self.results['evaluation']
            print(f"\nEvaluation Results:")
            print(f"  - Success Rate: {eval_metrics.get('avg_success_rate', 'N/A'):.1f}%")
            print(f"  - Station Utilization: {eval_metrics.get('station_utilization', 'N/A'):.1f}%")
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        return True

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Enhanced Bike Sharing System with GNN Integration'
    )
    parser.add_argument('--config', type=str, help='Path to config JSON')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['train', 'evaluate', 'full'],
                       help='Operation mode')
    
    args = parser.parse_args()
    
    # Show banner
    print("\n" + "=" * 60)
    print(" ENHANCED BIKE SHARING RL SYSTEM WITH GNN ".center(60))
    print("=" * 60)
    
    # Initialize system
    system = EnhancedBikeSharingSystem(config_path=args.config)
    
    # Execute based on mode
    success = False
    if args.mode == 'train':
        system.setup_gnn()
        success = system.train()
    elif args.mode == 'evaluate':
        system.setup_gnn()
        success = system.evaluate()
    elif args.mode == 'full':
        success = system.run_complete_pipeline()
    
    # Exit status
    if success:
        print("\n✓ Program completed successfully!")
        return 0
    else:
        print("\n✗ Program completed with errors")
        return 1

if __name__ == "__main__":
    sys.exit(main())
