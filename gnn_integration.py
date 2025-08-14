"""
GNN integration module - simplified version.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)

class GNNPredictor:
    """Simplified GNN predictor for demo."""
    
    def __init__(self, model_path=None, scaler_path=None, device='cpu'):
        self.device = device
        self.model_path = model_path
        logger.info(f"GNN Predictor initialized (demo mode)")
    
    def predict(self, env_state, station_mapping, horizon=3):
        """Generate mock demand predictions."""
        n_stations = len(station_mapping) if hasattr(station_mapping, '__len__') else 100
        
        # Generate realistic-looking predictions
        demand = np.random.randn(n_stations) * 5
        flows = np.abs(np.random.randn(n_stations, n_stations)) * 10
        np.fill_diagonal(flows, 0)  # No self-loops
        uncertainty = np.abs(demand) * 0.2
        
        return {
            'demand': demand,
            'flows': flows,
            'uncertainty': uncertainty,
            'horizon': horizon
        }

class HeatmapGenerator:
    """Generate heatmaps for spatial representation."""
    
    def __init__(self, city_bounds=None, resolution=64):
        self.bounds = city_bounds or {
            'min_lat': 52.1, 'max_lat': 52.4,
            'min_lon': 20.8, 'max_lon': 21.2
        }
        self.resolution = resolution
    
    def create_demand_heatmap(self, stations, predictions):
        """Create demand heatmap."""
        heatmap = np.random.rand(self.resolution, self.resolution)
        # Add some structure
        x, y = np.meshgrid(np.linspace(0, 1, self.resolution), 
                          np.linspace(0, 1, self.resolution))
        heatmap += np.exp(-((x-0.5)**2 + (y-0.5)**2) / 0.1)
        return heatmap / heatmap.max() if heatmap.max() > 0 else heatmap
    
    def create_bike_distribution_heatmap(self, stations, bike_counts):
        """Create bike distribution heatmap."""
        heatmap = np.random.rand(self.resolution, self.resolution) * 0.5
        # Add some hotspots
        for _ in range(5):
            cx, cy = np.random.randint(0, self.resolution, 2)
            x, y = np.meshgrid(range(self.resolution), range(self.resolution))
            heatmap += 0.5 * np.exp(-((x-cx)**2 + (y-cy)**2) / 100)
        return np.clip(heatmap, 0, 1)
    
    def create_pressure_heatmap(self, stations, bike_counts, capacities):
        """Create station pressure heatmap."""
        return self.create_bike_distribution_heatmap(stations, bike_counts)
    
    def create_poi_heatmap(self, stations):
        """Create POI density heatmap."""
        heatmap = np.ones((self.resolution, self.resolution)) * 0.3
        # Add city center
        x, y = np.meshgrid(np.linspace(0, 1, self.resolution), 
                          np.linspace(0, 1, self.resolution))
        heatmap += 0.7 * np.exp(-((x-0.5)**2 + (y-0.5)**2) / 0.2)
        return np.clip(heatmap, 0, 1)
    
    def create_weather_heatmap(self, weather_data, timestamp):
        """Create weather impact heatmap."""
        return np.ones((self.resolution, self.resolution)) * 0.7
