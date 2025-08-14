"""
Hybrid PPO network architecture combining CNN, GNN features, and MLP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


class EnhancedObservationSpace:
    """Enhanced observation space combining heatmaps, vectors, and graphs."""
    
    def __init__(self, n_stations, grid_size=(64, 64)):
        self.n_stations = n_stations
        self.grid_size = grid_size
        self.heatmap_channels = 5  # Number of different heatmap types
        
    def create_observation(self, state, gnn_predictions, heatmap_generator, stations_dict):
        """
        Create multi-modal observation from environment state.
        
        Returns:
            Dict with 'heatmaps', 'vectors', 'graphs' components
        """
        # Generate heatmaps (5 channels)
        heatmaps = self._create_heatmaps(state, gnn_predictions, heatmap_generator, stations_dict)
        
        # Create vector features
        vectors = self._create_vectors(state, gnn_predictions)
        
        # Create graph features (adjacency matrices)
        graphs = self._create_graphs(gnn_predictions)
        
        return {
            'heatmaps': heatmaps,
            'vectors': vectors,
            'graphs': graphs
        }
    
    def _create_heatmaps(self, state, gnn_predictions, heatmap_gen, stations):
        """Create stacked heatmaps for CNN processing."""
        heatmaps = []
        
        # 1. Current bike distribution
        bike_counts_dict = {
            stations[i]['id']: state['bike_counts'][i] 
            for i in range(len(state['bike_counts']))
        }
        bikes_heatmap = heatmap_gen.create_bike_distribution_heatmap(stations, bike_counts_dict)
        heatmaps.append(bikes_heatmap)
        
        # 2. Demand forecast from GNN
        demand_heatmap = heatmap_gen.create_demand_heatmap(
            stations, gnn_predictions.get('demand', np.zeros(self.n_stations))
        )
        heatmaps.append(demand_heatmap)
        
        # 3. Station pressure (fullness)
        capacities_dict = {
            stations[i]['id']: stations[i].get('capacity', 20) 
            for i in range(len(stations))
        }
        pressure_heatmap = heatmap_gen.create_pressure_heatmap(
            stations, bike_counts_dict, capacities_dict
        )
        heatmaps.append(pressure_heatmap)
        
        # 4. POI density
        poi_heatmap = heatmap_gen.create_poi_heatmap(stations)
        heatmaps.append(poi_heatmap)
        
        # 5. Weather impact
        weather_heatmap = heatmap_gen.create_weather_heatmap(
            state.get('weather', {}), state.get('timestamp')
        )
        heatmaps.append(weather_heatmap)
        
        # Stack into tensor [5, H, W]
        heatmaps_tensor = torch.tensor(np.stack(heatmaps), dtype=torch.float32)
        
        return heatmaps_tensor
    
    def _create_vectors(self, state, gnn_predictions):
        """Create vector features."""
        vectors = []
        
        # Global statistics
        bike_counts = state['bike_counts']
        total_bikes = np.sum(bike_counts)
        avg_bikes = np.mean(bike_counts)
        std_bikes = np.std(bike_counts)
        
        vectors.extend([total_bikes, avg_bikes, std_bikes])
        
        # Temporal encoding
        timestamp = state.get('timestamp')
        if timestamp:
            hour = timestamp.hour
            day_of_week = timestamp.weekday()
            is_weekend = 1.0 if day_of_week >= 5 else 0.0
            
            # Cyclical encoding
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)
            dow_sin = np.sin(2 * np.pi * day_of_week / 7)
            dow_cos = np.cos(2 * np.pi * day_of_week / 7)
            
            vectors.extend([hour_sin, hour_cos, dow_sin, dow_cos, is_weekend])
        else:
            vectors.extend([0, 0, 0, 0, 0])
        
        # GNN aggregated predictions
        if 'demand' in gnn_predictions:
            demand_mean = np.mean(gnn_predictions['demand'])
            demand_std = np.std(gnn_predictions['demand'])
            demand_max = np.max(np.abs(gnn_predictions['demand']))
            vectors.extend([demand_mean, demand_std, demand_max])
        else:
            vectors.extend([0, 0, 0])
        
        # Weather features
        weather = state.get('weather', {})
        temp = weather.get('temperature', 15.0)
        precipitation = weather.get('precipitation', 0.0)
        wind_speed = weather.get('wind_speed', 5.0)
        vectors.extend([temp, precipitation, wind_speed])
        
        return torch.tensor(vectors, dtype=torch.float32)
    
    def _create_graphs(self, gnn_predictions):
        """Create graph representations (flow matrices)."""
        if 'flows' in gnn_predictions:
            flows = gnn_predictions['flows']
            # Normalize flow matrix
            if flows.max() > 0:
                flows_normalized = flows / flows.max()
            else:
                flows_normalized = flows
        else:
            flows_normalized = np.zeros((self.n_stations, self.n_stations))
        
        # Add distance matrix if available
        if 'distance_matrix' in gnn_predictions:
            dist_matrix = gnn_predictions['distance_matrix']
            # Normalize and invert (closer = higher value)
            if dist_matrix.max() > 0:
                dist_normalized = 1.0 - (dist_matrix / dist_matrix.max())
            else:
                dist_normalized = dist_matrix
        else:
            dist_normalized = np.eye(self.n_stations)
        
        # Stack matrices
        graphs = np.stack([flows_normalized, dist_normalized])
        
        return torch.tensor(graphs, dtype=torch.float32)


class HybridFeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor combining CNN for heatmaps, GNN features, and MLP for vectors.
    """
    
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        
        # Get dimensions from observation space
        self.heatmap_shape = (5, 64, 64)  # [channels, height, width]
        self.vector_dim = 14  # Number of scalar features
        self.graph_shape = (2, 100, 100)  # [num_graphs, n_stations, n_stations]
        
        # CNN for spatial heatmaps
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        
        # Graph encoder (simplified - processes flow matrices)
        self.graph_encoder = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU()
        )
        
        # MLP for vector features
        self.vector_encoder = nn.Sequential(
            nn.Linear(self.vector_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Fusion layer
        cnn_output_dim = 128 * 8 * 8  # 8192
        graph_output_dim = 128
        vector_output_dim = 128
        total_dim = cnn_output_dim + graph_output_dim + vector_output_dim
        
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, features_dim),
            nn.ReLU()
        )
    
    def forward(self, observations):
        """
        Process multi-modal observations.
        
        Args:
            observations: Dict or tensor with observation components
        """
        if isinstance(observations, dict):
            # Extract components
            heatmaps = observations['heatmaps']
            vectors = observations['vectors']
            graphs = observations['graphs']
        else:
            # If tensor, split into components (for compatibility)
            # This requires knowing the exact split points
            # For now, assume it's already a processed feature vector
            return observations
        
        # Process each modality
        # CNN for heatmaps
        spatial_features = self.spatial_encoder(heatmaps)
        spatial_features = spatial_features.view(spatial_features.size(0), -1)
        
        # Process graphs
        graph_features = self.graph_encoder(graphs)
        
        # Process vectors
        vector_features = self.vector_encoder(vectors)
        
        # Concatenate all features
        combined = torch.cat([spatial_features, graph_features, vector_features], dim=1)
        
        # Fusion
        fused_features = self.fusion(combined)
        
        return fused_features


class HybridPPOPolicy(ActorCriticPolicy):
    """
    Custom PPO policy using the hybrid feature extractor.
    """
    
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        # Use our custom feature extractor
        kwargs["features_extractor_class"] = HybridFeatureExtractor
        kwargs["features_extractor_kwargs"] = {"features_dim": 256}
        
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)


class MultiModalObservationWrapper:
    """
    Wrapper to convert standard observations to multi-modal format.
    """
    
    def __init__(self, env, gnn_predictor, heatmap_generator, stations_info):
        self.env = env
        self.gnn_predictor = gnn_predictor
        self.heatmap_generator = heatmap_generator
        self.stations_info = stations_info
        self.enhanced_obs_space = EnhancedObservationSpace(
            n_stations=env.num_stations,
            grid_size=(64, 64)
        )
        
        # Define new observation space for stable-baselines3
        self.observation_space = spaces.Dict({
            'heatmaps': spaces.Box(
                low=0, high=1, 
                shape=(5, 64, 64), 
                dtype=np.float32
            ),
            'vectors': spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(14,),
                dtype=np.float32
            ),
            'graphs': spaces.Box(
                low=0, high=1,
                shape=(2, env.num_stations, env.num_stations),
                dtype=np.float32
            )
        })
        
        self.action_space = env.action_space
    
    def reset(self, **kwargs):
        """Reset environment and return multi-modal observation."""
        obs, info = self.env.reset(**kwargs)
        
        # Get current state
        state = self._extract_state_from_obs(obs)
        
        # Get GNN predictions
        gnn_predictions = self.gnn_predictor.predict(
            state, 
            self.env.station_uids,
            horizon=3
        )
        
        # Create enhanced observation
        enhanced_obs = self.enhanced_obs_space.create_observation(
            state, 
            gnn_predictions,
            self.heatmap_generator,
            self.stations_info
        )
        
        return enhanced_obs, info
    
    def step(self, action):
        """Execute action and return multi-modal observation."""
        obs, reward, done, truncated, info = self.env.step(action)
        
        # Get current state
        state = self._extract_state_from_obs(obs)
        
        # Get GNN predictions
        gnn_predictions = self.gnn_predictor.predict(
            state,
            self.env.station_uids,
            horizon=3
        )
        
        # Create enhanced observation
        enhanced_obs = self.enhanced_obs_space.create_observation(
            state,
            gnn_predictions,
            self.heatmap_generator,
            self.stations_info
        )
        
        # Enhance reward with GNN predictions
        enhanced_reward = self._enhance_reward(
            reward, action, gnn_predictions, info
        )
        
        return enhanced_obs, enhanced_reward, done, truncated, info
    
    def _extract_state_from_obs(self, obs):
        """Extract state dictionary from flat observation vector."""
        # This needs to match the observation structure of the base environment
        state = {
            'bike_counts': obs[:self.env.num_stations],
            'timestamp': self.env.time_steps[self.env.current_step] if self.env.current_step < len(self.env.time_steps) else None,
            'weather': self.env.weather_data,
            'station_coords': getattr(self.env, 'station_coords', {})
        }
        return state
    
    def _enhance_reward(self, base_reward, action, gnn_predictions, info):
        """
        Enhance reward using GNN predictions.
        """
        enhanced_reward = base_reward
        
        # Bonus for actions aligned with predicted flow
        if 'flows' in gnn_predictions and info.get('bikes_moved', 0) > 0:
            from_station = action[0]
            to_station = action[1]
            predicted_flow = gnn_predictions['flows'][from_station, to_station]
            
            # Alignment bonus (higher if moving bikes where flow is predicted)
            flow_alignment = min(predicted_flow / 10.0, 0.5)
            enhanced_reward += flow_alignment * 0.2
        
        # Proactive bonus for addressing predicted demand
        if 'demand' in gnn_predictions:
            predicted_demand = gnn_predictions['demand']
            to_station = action[1]
            
            # Bonus for moving bikes to stations with predicted shortage
            if predicted_demand[to_station] < -5:  # Predicted shortage
                enhanced_reward += 0.1
        
        # Penalty for ignoring high uncertainty areas
        if 'uncertainty' in gnn_predictions and gnn_predictions['uncertainty'] is not None:
            uncertainty = gnn_predictions['uncertainty']
            from_station = action[0]
            
            # Penalty for moving bikes from uncertain areas
            if uncertainty[from_station] > 0.5 and info.get('bikes_moved', 0) > 0:
                enhanced_reward -= 0.05
        
        return enhanced_reward