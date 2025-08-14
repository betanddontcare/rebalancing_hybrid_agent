"""
Script to run enhanced training with GNN integration.
"""

import os
import sys
import argparse
import json
import logging
from datetime import datetime
from enhanced_training import train_enhanced_agent_with_gnn
from config import OPTIMAL_REWARD_WEIGHTS, TRAINING_CONFIG, DATA_DIR
from utils import setup_logging, get_data_file_path

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train enhanced RL agent with GNN integration')
    
    # Data paths
    parser.add_argument('--trips-path', type=str,
                      default=get_data_file_path('trips.json'),
                      help='Path to trips JSON file')
    parser.add_argument('--bike-counts-path', type=str,
                      default=get_data_file_path('stations.json'),
                      help='Path to bike counts JSON file')
    parser.add_argument('--station-info-path', type=str,
                      default=get_data_file_path('output_1.json'),
                      help='Path to station info JSON file')
    parser.add_argument('--attributes-path', type=str,
                      default=get_data_file_path('attributes.geojson'),
                      help='Path to station attributes GeoJSON file')
    parser.add_argument('--weather-path', type=str,
                      default=get_data_file_path('weather.csv'),
                      help='Path to weather CSV file')
    
    # GNN model paths
    parser.add_argument('--gnn-model-path', type=str,
                      default='best_trips_count_model.pth',
                      help='Path to trained GNN model')
    parser.add_argument('--gnn-scaler-path', type=str,
                      default='edge_attr_scaler.pkl',
                      help='Path to GNN scaler pickle file')
    
    # Training parameters
    parser.add_argument('--num-stations', type=int, default=100,
                      help='Number of stations to include')
    parser.add_argument('--start-date', type=str,
                      default=TRAINING_CONFIG['optimal_training_period']['start'],
                      help='Training start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str,
                      default=TRAINING_CONFIG['optimal_training_period']['end'],
                      help='Training end date (YYYY-MM-DD)')
    parser.add_argument('--timesteps', type=int, default=200000,
                      help='Total training timesteps')
    parser.add_argument('--max-bikes', type=int, default=None,
                      help='Maximum bikes/users to consider (None for all)')
    
    # Model configuration
    parser.add_argument('--use-cnn', action='store_true', default=True,
                      help='Use CNN for heatmap processing')
    parser.add_argument('--use-gnn', action='store_true', default=True,
                      help='Use GNN predictions')
    parser.add_argument('--no-cnn', action='store_false', dest='use_cnn',
                      help='Disable CNN')
    parser.add_argument('--no-gnn', action='store_false', dest='use_gnn',
                      help='Disable GNN')
    
    # Hyperparameters
    parser.add_argument('--learning-rate', type=float, default=0.0001,
                      help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=256,
                      help='Batch size')
    parser.add_argument('--n-epochs', type=int, default=15,
                      help='Number of epochs per batch')
    
    # System
    parser.add_argument('--device', type=str, default='auto',
                      choices=['auto', 'cpu', 'cuda'],
                      help='Device to use for training')
    parser.add_argument('--seed', type=int, default=42,
                      help='Random seed')
    parser.add_argument('--output-dir', type=str,
                      default=f"enhanced_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                      help='Output directory for model and logs')
    
    # Reward weights override
    parser.add_argument('--reward-weights-json', type=str, default=None,
                      help='Path to JSON file with custom reward weights')
    
    args = parser.parse_args()
    
    # Load custom reward weights if provided
    reward_weights = OPTIMAL_REWARD_WEIGHTS.copy()
    if args.reward_weights_json:
        try:
            with open(args.reward_weights_json, 'r') as f:
                custom_weights = json.load(f)
            reward_weights.update(custom_weights)
            logger.info(f"Loaded custom reward weights from {args.reward_weights_json}")
        except Exception as e:
            logger.warning(f"Failed to load custom reward weights: {e}, using defaults")
    
    # Validate file existence
    required_files = [
        ('trips-path', args.trips_path),
        ('bike-counts-path', args.bike_counts_path),
        ('station-info-path', args.station_info_path),
        ('attributes-path', args.attributes_path)
    ]
    
    missing_files = []
    for name, path in required_files:
        if not os.path.exists(path):
            missing_files.append(f"{name}: {path}")
    
    if missing_files:
        logger.error(f"Missing required files:")
        for f in missing_files:
            logger.error(f"  - {f}")
        return 1
    
    # Check GNN model if enabled
    if args.use_gnn:
        if not os.path.exists(args.gnn_model_path):
            logger.warning(f"GNN model not found at {args.gnn_model_path}")
            logger.warning("Training will proceed without GNN predictions")
            args.use_gnn = False
        else:
            logger.info(f"GNN model found at {args.gnn_model_path}")
    
    # Print configuration
    logger.info("=" * 60)
    logger.info("Enhanced Training Configuration")
    logger.info("=" * 60)
    logger.info(f"Number of stations: {args.num_stations}")
    logger.info(f"Training period: {args.start_date} to {args.end_date}")
    logger.info(f"Total timesteps: {args.timesteps}")
    logger.info(f"Max bikes/users: {args.max_bikes or 'all'}")
    logger.info(f"Use CNN: {args.use_cnn}")
    logger.info(f"Use GNN: {args.use_gnn}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"N epochs: {args.n_epochs}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("=" * 60)
    
    # Run training
    try:
        logger.info("Starting enhanced training...")
        
        model, metrics = train_enhanced_agent_with_gnn(
            json_trips_path=args.trips_path,
            json_bike_counts_path=args.bike_counts_path,
            station_info_json=args.station_info_path,
            station_attributes_path=args.attributes_path,
            weather_csv_path=args.weather_path,
            gnn_model_path=args.gnn_model_path if args.use_gnn else None,
            gnn_scaler_path=args.gnn_scaler_path if args.use_gnn else None,
            output_dir=args.output_dir,
            n_stations=args.num_stations,
            start_date=args.start_date,
            end_date=args.end_date,
            total_timesteps=args.timesteps,
            seed=args.seed,
            device=args.device,
            max_bikes_users=args.max_bikes,
            reward_weights=reward_weights,
            use_cnn=args.use_cnn,
            use_gnn=args.use_gnn,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs
        )
        
        # Save metrics to file
        metrics_path = os.path.join(args.output_dir, 'training_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info("=" * 60)
        logger.info("Training Completed Successfully!")
        logger.info("=" * 60)
        logger.info(f"Model saved to: {args.output_dir}/enhanced_model.zip")
        logger.info(f"Metrics saved to: {metrics_path}")
        logger.info(f"Final reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
        logger.info(f"Success rate: {metrics['success_rate_eval']:.2f}%")
        
        if args.use_gnn:
            logger.info(f"GNN alignment: {metrics['gnn_alignment']:.3f}")
            logger.info(f"Proactive score: {metrics['proactive_score']:.3f}")
        
        logger.info(f"Training duration: {metrics['training_duration']:.1f} seconds")
        logger.info("=" * 60)
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())