"""
Data loading utilities for Emergency Resource Allocation System
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import os
from datetime import datetime


class DataLoader:
    """Main data loader for the emergency resource allocation system"""
    
    def __init__(self, data_dir: str = 'data'):
        """
        Initialize data loader
        
        Args:
            data_dir: Directory containing the CSV files
        """
        self.data_dir = data_dir
        self.resources_file = os.path.join(data_dir, 'resources.csv')
        self.incidents_file = os.path.join(data_dir, 'incidents.csv')
        self.map_nodes_file = os.path.join(data_dir, 'map_nodes.csv')
    
    def load_resources(self) -> pd.DataFrame:
        """
        Load resources data from CSV
        
        Returns:
            DataFrame with resource information
        """
        try:
            df = pd.read_csv(self.resources_file)
            
            # Data validation and preprocessing
            required_columns = ['resource_id', 'resource_type', 'current_x', 'current_y', 
                              'capacity', 'speed_kmh', 'availability']
            
            for col in required_columns:
                if col not in df.columns:
                    raise ValueError(f"Missing required column: {col}")
            
            # Convert availability to boolean for easier processing
            df['is_available'] = df['availability'] == 'available'
            
            return df
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Resources file not found: {self.resources_file}")
        except Exception as e:
            raise Exception(f"Error loading resources data: {str(e)}")
    
    def load_incidents(self) -> pd.DataFrame:
        """
        Load incidents data from CSV
        
        Returns:
            DataFrame with incident information
        """
        try:
            df = pd.read_csv(self.incidents_file)
            
            # Data validation
            required_columns = ['incident_id', 'incident_type', 'location_x', 'location_y', 
                              'severity', 'priority', 'resources_needed']
            
            for col in required_columns:
                if col not in df.columns:
                    raise ValueError(f"Missing required column: {col}")
            
            # Parse resources_needed field
            df['parsed_resources_needed'] = df['resources_needed'].apply(self._parse_resources_needed)
            
            # Convert timestamp if exists
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Convert severity to numerical scale
            severity_map = {'low': 1, 'medium': 2, 'high': 3, 'critical': 4}
            df['severity_score'] = df['severity'].map(severity_map)
            
            return df
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Incidents file not found: {self.incidents_file}")
        except Exception as e:
            raise Exception(f"Error loading incidents data: {str(e)}")
    
    def load_map_nodes(self) -> pd.DataFrame:
        """
        Load map nodes data from CSV
        
        Returns:
            DataFrame with map node information
        """
        try:
            df = pd.read_csv(self.map_nodes_file)
            
            # Data validation
            required_columns = ['node_id', 'x_coord', 'y_coord', 'node_type', 'risk_level']
            
            for col in required_columns:
                if col not in df.columns:
                    raise ValueError(f"Missing required column: {col}")
            
            # Parse connected nodes
            if 'connected_nodes' in df.columns:
                df['parsed_connections'] = df['connected_nodes'].apply(self._parse_connections)
            
            # Convert population density to numerical values
            if 'population_density' in df.columns:
                density_map = {'low': 1, 'medium': 2, 'high': 3, 'very_high': 4}
                df['density_score'] = df['population_density'].map(density_map)
            
            return df
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Map nodes file not found: {self.map_nodes_file}")
        except Exception as e:
            raise Exception(f"Error loading map nodes data: {str(e)}")
    
    def _parse_resources_needed(self, resources_str: str) -> Dict[str, int]:
        """
        Parse resources_needed string into dictionary
        
        Args:
            resources_str: String like "police:3|ambulance:2|drone:1"
            
        Returns:
            Dictionary with resource type as key and count as value
        """
        result = {}
        if pd.isna(resources_str) or not resources_str:
            return result
            
        try:
            pairs = resources_str.split('|')
            for pair in pairs:
                if ':' in pair:
                    resource_type, count = pair.split(':')
                    result[resource_type.strip()] = int(count.strip())
            return result
        except Exception:
            return {}
    
    def _parse_connections(self, connections_str: str) -> List[str]:
        """
        Parse connected_nodes string into list
        
        Args:
            connections_str: String like "N001,N002,N003"
            
        Returns:
            List of connected node IDs
        """
        if pd.isna(connections_str) or not connections_str:
            return []
            
        try:
            # Remove quotes if present
            connections_str = connections_str.strip('"')
            return [node.strip() for node in connections_str.split(',') if node.strip()]
        except Exception:
            return []
    
    def get_available_resources(self) -> pd.DataFrame:
        """
        Get only available resources
        
        Returns:
            DataFrame with available resources only
        """
        resources = self.load_resources()
        return resources[resources['is_available']].copy()
    
    def get_high_priority_incidents(self) -> pd.DataFrame:
        """
        Get high priority incidents (priority 1 and 2)
        
        Returns:
            DataFrame with high priority incidents
        """
        incidents = self.load_incidents()
        return incidents[incidents['priority'] <= 2].copy()
    
    def get_resource_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of resources
        
        Returns:
            Dictionary with resource summary information
        """
        resources = self.load_resources()
        
        summary = {
            'total_resources': len(resources),
            'available_resources': len(resources[resources['is_available']]),
            'by_type': resources.groupby('resource_type').size().to_dict(),
            'available_by_type': resources[resources['is_available']].groupby('resource_type').size().to_dict(),
            'average_speed': resources['speed_kmh'].mean(),
            'total_capacity': resources['capacity'].sum()
        }
        
        return summary
    
    def get_incident_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of incidents
        
        Returns:
            Dictionary with incident summary information
        """
        incidents = self.load_incidents()
        
        summary = {
            'total_incidents': len(incidents),
            'by_severity': incidents.groupby('severity').size().to_dict(),
            'by_type': incidents.groupby('incident_type').size().to_dict(),
            'high_priority_count': len(incidents[incidents['priority'] <= 2]),
            'total_affected_people': incidents['affected_people'].sum(),
            'average_severity_score': incidents['severity_score'].mean()
        }
        
        return summary
    
    def calculate_distance_matrix(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame) -> np.ndarray:
        """
        Calculate Euclidean distance matrix between resources and incidents
        
        Args:
            resources_df: DataFrame with resource locations
            incidents_df: DataFrame with incident locations
            
        Returns:
            2D numpy array with distances (resources x incidents)
        """
        resource_coords = resources_df[['current_x', 'current_y']].values
        incident_coords = incidents_df[['location_x', 'location_y']].values
        
        # Calculate Euclidean distances
        distances = np.sqrt(
            (resource_coords[:, np.newaxis, 0] - incident_coords[np.newaxis, :, 0]) ** 2 +
            (resource_coords[:, np.newaxis, 1] - incident_coords[np.newaxis, :, 1]) ** 2
        )
        
        return distances


def load_all_data(data_dir: str = 'data') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load all datasets
    
    Args:
        data_dir: Directory containing the CSV files
        
    Returns:
        Tuple of (resources_df, incidents_df, map_nodes_df)
    """
    loader = DataLoader(data_dir)
    
    resources_df = loader.load_resources()
    incidents_df = loader.load_incidents()
    map_nodes_df = loader.load_map_nodes()
    
    return resources_df, incidents_df, map_nodes_df


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader()
    
    print("Loading test data...")
    resources = loader.load_resources()
    incidents = loader.load_incidents()
    map_nodes = loader.load_map_nodes()
    
    print(f"\nLoaded {len(resources)} resources")
    print(f"Loaded {len(incidents)} incidents")
    print(f"Loaded {len(map_nodes)} map nodes")
    
    print("\nResource Summary:")
    print(loader.get_resource_summary())
    
    print("\nIncident Summary:")
    print(loader.get_incident_summary())
