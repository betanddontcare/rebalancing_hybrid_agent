"""
Enhanced environment with GNN integration - simplified.
"""

import numpy as np
import logging
from gnn_integration import GNNPredictor, HeatmapGenerator

logger = logging.getLogger(__name__)

class GNNIntegratedBikeSharingEnv:
    """Simplified enhanced environment."""
    
    def __init__(self, n_stations=100, use_gnn=True, **kwargs):
        self.n_stations = n_stations
        self.use_gnn = use_gnn
        self.current_step = 0
        self.max_steps = 100
        
        # Initialize components
        if use_gnn:
            self.gnn_predictor = GNNPredictor()
            self.heatmap_generator = HeatmapGenerator()
        else:
            self.gnn_predictor = None
            self.heatmap_generator = None
            
        # Initialize state
        self.bike_counts = np.random.randint(0, 20, n_stations)
        self.station_capacities = np.ones(n_stations) * 20
        
        logger.info(f"Enhanced environment initialized with {n_stations} stations")
    
    def reset(self):
        """Reset environment."""
        self.current_step = 0
        self.bike_counts = np.random.randint(0, 20, self.n_stations)
        return self._get_observation()
    
    def step(self, action):
        """Execute action."""
        self.current_step += 1
        
        # Simple state transition
        if len(action) >= 3:
            from_station, to_station, n_bikes = action[:3]
            # Move bikes
            if from_station < self.n_stations and to_station < self.n_stations:
                move = min(n_bikes, self.bike_counts[from_station])
                self.bike_counts[from_station] -= move
                self.bike_counts[to_station] = min(
                    self.bike_counts[to_station] + move,
                    self.station_capacities[to_station]
                )
        
        # Calculate reward
        reward = self._calculate_reward()
        done = self.current_step >= self.max_steps
        
        return self._get_observation(), reward, done, False, {}
    
    def _get_observation(self):
        """Get current observation."""
        obs = {
            'bike_counts': self.bike_counts.copy(),
            'step': self.current_step,
            'capacities': self.station_capacities.copy()
        }
        
        if self.use_gnn and self.gnn_predictor:
            predictions = self.gnn_predictor.predict(
                obs, list(range(self.n_stations))
            )
            obs['gnn_predictions'] = predictions
        
        return obs
    
    def _calculate_reward(self):
        """Calculate reward."""
        # Simple reward: negative of imbalance
        imbalance = np.std(self.bike_counts / self.station_capacities)
        return -imbalance
