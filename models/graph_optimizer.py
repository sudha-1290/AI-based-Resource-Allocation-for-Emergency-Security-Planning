"""
Graph-based Optimization for Resource Allocation using NetworkX
"""

import networkx as nx
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from scipy.spatial.distance import cdist
import math


class CityGraph:
    """
    Graph representation of city network for resource allocation
    """
    
    def __init__(self, map_nodes_df: pd.DataFrame):
        """
        Initialize city graph from map nodes data
        
        Args:
            map_nodes_df: DataFrame containing map node information
        """
        self.nodes_df = map_nodes_df.copy()
        self.graph = nx.Graph()
        self.build_graph()
    
    def build_graph(self):
        """Build NetworkX graph from map nodes data"""
        # Add nodes with attributes
        for _, node in self.nodes_df.iterrows():
            self.graph.add_node(
                node['node_id'],
                x=node['x_coord'],
                y=node['y_coord'],
                node_type=node['node_type'],
                risk_level=node['risk_level'],
                density_score=node.get('density_score', 1)
            )
        
        # Add edges based on connections
        for _, node in self.nodes_df.iterrows():
            if 'parsed_connections' in node and node['parsed_connections']:
                for connected_node in node['parsed_connections']:
                    if connected_node in self.graph.nodes:
                        # Calculate edge weight based on distance and risk
                        source_pos = (node['x_coord'], node['y_coord'])
                        target_node = self.nodes_df[self.nodes_df['node_id'] == connected_node].iloc[0]
                        target_pos = (target_node['x_coord'], target_node['y_coord'])
                        
                        distance = math.sqrt(
                            (source_pos[0] - target_pos[0]) ** 2 + 
                            (source_pos[1] - target_pos[1]) ** 2
                        )
                        
                        # Weight includes distance and average risk level
                        avg_risk = (node['risk_level'] + target_node['risk_level']) / 2
                        weight = distance * (1 + avg_risk)
                        
                        self.graph.add_edge(node['node_id'], connected_node, weight=weight, distance=distance)
    
    def find_shortest_path(self, source_node: str, target_node: str) -> Tuple[List[str], float]:
        """
        Find shortest path between two nodes
        
        Args:
            source_node: Starting node ID
            target_node: Target node ID
            
        Returns:
            Tuple of (path, total_distance)
        """
        try:
            path = nx.shortest_path(self.graph, source_node, target_node, weight='weight')
            distance = nx.shortest_path_length(self.graph, source_node, target_node, weight='weight')
            return path, distance
        except nx.NetworkXNoPath:
            return [], float('inf')
    
    def find_nearest_node(self, x: float, y: float) -> str:
        """
        Find nearest graph node to given coordinates
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            Node ID of nearest node
        """
        min_distance = float('inf')
        nearest_node = None
        
        for node_id in self.graph.nodes:
            node_x = self.graph.nodes[node_id]['x']
            node_y = self.graph.nodes[node_id]['y']
            distance = math.sqrt((x - node_x) ** 2 + (y - node_y) ** 2)
            
            if distance < min_distance:
                min_distance = distance
                nearest_node = node_id
        
        return nearest_node
    
    def get_high_risk_areas(self, threshold: float = 0.5) -> List[str]:
        """
        Get nodes in high-risk areas
        
        Args:
            threshold: Risk level threshold
            
        Returns:
            List of high-risk node IDs
        """
        high_risk_nodes = []
        for node_id in self.graph.nodes:
            if self.graph.nodes[node_id]['risk_level'] >= threshold:
                high_risk_nodes.append(node_id)
        
        return high_risk_nodes
    
    def calculate_coverage_score(self, resource_positions: List[Tuple[float, float]], 
                                coverage_radius: float = 5.0) -> float:
        """
        Calculate coverage score for given resource positions
        
        Args:
            resource_positions: List of (x, y) resource positions
            coverage_radius: Maximum effective radius for resources
            
        Returns:
            Coverage score (0-1)
        """
        covered_nodes = set()
        total_importance = 0
        covered_importance = 0
        
        for node_id in self.graph.nodes:
            node_x = self.graph.nodes[node_id]['x']
            node_y = self.graph.nodes[node_id]['y']
            density_score = self.graph.nodes[node_id]['density_score']
            
            # Node importance based on density and risk
            importance = density_score * (1 + self.graph.nodes[node_id]['risk_level'])
            total_importance += importance
            
            # Check if covered by any resource
            for res_x, res_y in resource_positions:
                distance = math.sqrt((node_x - res_x) ** 2 + (node_y - res_y) ** 2)
                if distance <= coverage_radius:
                    covered_nodes.add(node_id)
                    covered_importance += importance
                    break
        
        return covered_importance / total_importance if total_importance > 0 else 0


class GraphBasedOptimizer:
    """
    Graph-based optimizer for resource allocation
    """
    
    def __init__(self, city_graph: CityGraph):
        """
        Initialize optimizer with city graph
        
        Args:
            city_graph: CityGraph instance
        """
        self.city_graph = city_graph
    
    def optimize_resource_allocation(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame,
                                   objective: str = 'minimize_response_time') -> List[Dict]:
        """
        Optimize resource allocation using graph-based approach
        
        Args:
            resources_df: Available resources DataFrame
            incidents_df: Active incidents DataFrame
            objective: Optimization objective ('minimize_response_time', 'maximize_coverage')
            
        Returns:
            List of allocation recommendations
        """
        available_resources = resources_df[resources_df['is_available']].copy()
        
        if objective == 'minimize_response_time':
            return self._minimize_response_time_allocation(available_resources, incidents_df)
        elif objective == 'maximize_coverage':
            return self._maximize_coverage_allocation(available_resources, incidents_df)
        else:
            raise ValueError(f"Unknown objective: {objective}")
    
    def _minimize_response_time_allocation(self, resources_df: pd.DataFrame, 
                                         incidents_df: pd.DataFrame) -> List[Dict]:
        """
        Allocate resources to minimize total response time
        
        Args:
            resources_df: Available resources
            incidents_df: Active incidents
            
        Returns:
            List of allocation recommendations
        """
        allocations = []
        available_resources = resources_df.copy()
        remaining_incidents = incidents_df.copy()
        
        # Sort incidents by priority (1 = highest priority)
        remaining_incidents = remaining_incidents.sort_values('priority')
        
        for _, incident in remaining_incidents.iterrows():
            if len(available_resources) == 0:
                break
            
            incident_node = self.city_graph.find_nearest_node(
                incident['location_x'], incident['location_y']
            )
            
            best_resource = None
            min_response_time = float('inf')
            
            # Find best resource for this incident
            for _, resource in available_resources.iterrows():
                resource_node = self.city_graph.find_nearest_node(
                    resource['current_x'], resource['current_y']
                )
                
                # Calculate path-based response time
                path, path_length = self.city_graph.find_shortest_path(resource_node, incident_node)
                
                if path:
                    # Estimate response time based on path length and resource speed
                    response_time = (path_length / resource['speed_kmh']) * 60  # Convert to minutes
                    
                    # Apply priority weighting
                    weighted_time = response_time / (5.0 / incident['priority'])
                    
                    if weighted_time < min_response_time:
                        min_response_time = weighted_time
                        best_resource = resource
            
            # Allocate best resource to incident
            if best_resource is not None:
                allocation = {
                    'resource_id': best_resource['resource_id'],
                    'resource_type': best_resource['resource_type'],
                    'incident_id': incident['incident_id'],
                    'incident_type': incident['incident_type'],
                    'estimated_response_time': min_response_time,
                    'allocation_method': 'graph_shortest_path',
                    'confidence': 0.85
                }
                allocations.append(allocation)
                
                # Remove allocated resource
                available_resources = available_resources[
                    available_resources['resource_id'] != best_resource['resource_id']
                ]
        
        return allocations
    
    def _maximize_coverage_allocation(self, resources_df: pd.DataFrame, 
                                    incidents_df: pd.DataFrame) -> List[Dict]:
        """
        Allocate resources to maximize area coverage
        
        Args:
            resources_df: Available resources
            incidents_df: Active incidents
            
        Returns:
            List of allocation recommendations
        """
        allocations = []
        
        # Get high-risk areas that need coverage
        high_risk_nodes = self.city_graph.get_high_risk_areas(threshold=0.4)
        
        # Calculate incident density map
        incident_positions = [(row['location_x'], row['location_y']) 
                            for _, row in incidents_df.iterrows()]
        
        # For each resource type, find optimal positions
        resource_types = resources_df['resource_type'].unique()
        
        for resource_type in resource_types:
            type_resources = resources_df[resources_df['resource_type'] == resource_type]
            
            if len(type_resources) == 0:
                continue
            
            # Select strategic positions for this resource type
            if resource_type == 'drone':
                # Drones for surveillance - position near high-risk areas
                target_nodes = high_risk_nodes[:len(type_resources)]
            else:
                # Police/ambulance - position near incident clusters
                target_nodes = self._find_incident_clusters(incidents_df, len(type_resources))
            
            # Assign resources to target positions
            for i, (_, resource) in enumerate(type_resources.iterrows()):
                if i < len(target_nodes):
                    target_node = target_nodes[i]
                    target_x = self.city_graph.graph.nodes[target_node]['x']
                    target_y = self.city_graph.graph.nodes[target_node]['y']
                    
                    # Find nearest incident to assign
                    nearest_incident = self._find_nearest_incident(
                        target_x, target_y, incidents_df
                    )
                    
                    if nearest_incident is not None:
                        distance = math.sqrt(
                            (target_x - nearest_incident['location_x']) ** 2 +
                            (target_y - nearest_incident['location_y']) ** 2
                        )
                        response_time = (distance / resource['speed_kmh']) * 60
                        
                        allocation = {
                            'resource_id': resource['resource_id'],
                            'resource_type': resource['resource_type'],
                            'incident_id': nearest_incident['incident_id'],
                            'incident_type': nearest_incident['incident_type'],
                            'estimated_response_time': response_time,
                            'allocation_method': 'graph_coverage_optimization',
                            'confidence': 0.75
                        }
                        allocations.append(allocation)
        
        return allocations
    
    def _find_incident_clusters(self, incidents_df: pd.DataFrame, n_clusters: int) -> List[str]:
        """
        Find cluster centers for incidents
        
        Args:
            incidents_df: Incidents DataFrame
            n_clusters: Number of clusters to find
            
        Returns:
            List of node IDs representing cluster centers
        """
        if len(incidents_df) == 0:
            return []
        
        # Simple clustering - divide area into grid
        positions = incidents_df[['location_x', 'location_y']].values
        
        if len(positions) <= n_clusters:
            # If fewer incidents than clusters, use all incident positions
            cluster_centers = []
            for _, incident in incidents_df.iterrows():
                nearest_node = self.city_graph.find_nearest_node(
                    incident['location_x'], incident['location_y']
                )
                cluster_centers.append(nearest_node)
            return cluster_centers
        
        # Use K-means-like approach to find cluster centers
        from sklearn.cluster import KMeans
        
        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_centers = kmeans.fit(positions).cluster_centers_
            
            # Convert cluster centers to nearest graph nodes
            center_nodes = []
            for center in cluster_centers:
                nearest_node = self.city_graph.find_nearest_node(center[0], center[1])
                center_nodes.append(nearest_node)
            
            return center_nodes
        
        except ImportError:
            # Fallback if sklearn not available - use simple grid-based clustering
            x_coords = positions[:, 0]
            y_coords = positions[:, 1]
            
            x_min, x_max = x_coords.min(), x_coords.max()
            y_min, y_max = y_coords.min(), y_coords.max()
            
            grid_size = int(math.sqrt(n_clusters))
            cluster_centers = []
            
            for i in range(grid_size):
                for j in range(grid_size):
                    if len(cluster_centers) >= n_clusters:
                        break
                    
                    center_x = x_min + (i + 0.5) * (x_max - x_min) / grid_size
                    center_y = y_min + (j + 0.5) * (y_max - y_min) / grid_size
                    
                    nearest_node = self.city_graph.find_nearest_node(center_x, center_y)
                    cluster_centers.append(nearest_node)
            
            return cluster_centers
    
    def _find_nearest_incident(self, x: float, y: float, incidents_df: pd.DataFrame) -> Optional[Dict]:
        """
        Find nearest incident to given coordinates
        
        Args:
            x: X coordinate
            y: Y coordinate
            incidents_df: Incidents DataFrame
            
        Returns:
            Nearest incident as dictionary or None
        """
        min_distance = float('inf')
        nearest_incident = None
        
        for _, incident in incidents_df.iterrows():
            distance = math.sqrt(
                (x - incident['location_x']) ** 2 + 
                (y - incident['location_y']) ** 2
            )
            
            if distance < min_distance:
                min_distance = distance
                nearest_incident = incident.to_dict()
        
        return nearest_incident
    
    def evaluate_allocation_quality(self, allocations: List[Dict], 
                                  resources_df: pd.DataFrame, 
                                  incidents_df: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate quality of allocation strategy
        
        Args:
            allocations: List of allocations
            resources_df: Resources DataFrame
            incidents_df: Incidents DataFrame
            
        Returns:
            Dictionary with quality metrics
        """
        if not allocations:
            return {
                'average_response_time': float('inf'),
                'coverage_score': 0.0,
                'allocation_efficiency': 0.0,
                'priority_compliance': 0.0
            }
        
        response_times = [alloc['estimated_response_time'] for alloc in allocations]
        
        # Calculate coverage score
        allocated_resource_positions = []
        for allocation in allocations:
            resource = resources_df[
                resources_df['resource_id'] == allocation['resource_id']
            ].iloc[0]
            allocated_resource_positions.append((resource['current_x'], resource['current_y']))
        
        coverage_score = self.city_graph.calculate_coverage_score(allocated_resource_positions)
        
        # Calculate priority compliance (higher priority incidents get resources first)
        allocated_incident_ids = [alloc['incident_id'] for alloc in allocations]
        allocated_incidents = incidents_df[incidents_df['incident_id'].isin(allocated_incident_ids)]
        
        if len(allocated_incidents) > 0:
            priority_score = (5.0 / allocated_incidents['priority'].mean())
        else:
            priority_score = 0.0
        
        # Allocation efficiency (percentage of available resources used)
        available_resources = resources_df[resources_df['is_available']]
        efficiency = len(allocations) / len(available_resources) if len(available_resources) > 0 else 0
        
        return {
            'average_response_time': np.mean(response_times),
            'coverage_score': coverage_score,
            'allocation_efficiency': efficiency,
            'priority_compliance': priority_score
        }


def create_graph_optimizer(map_nodes_df: pd.DataFrame) -> GraphBasedOptimizer:
    """
    Create graph-based optimizer
    
    Args:
        map_nodes_df: Map nodes DataFrame
        
    Returns:
        GraphBasedOptimizer instance
    """
    city_graph = CityGraph(map_nodes_df)
    return GraphBasedOptimizer(city_graph)


if __name__ == "__main__":
    # Test the graph optimizer
    from data.data_loader import DataLoader
    
    loader = DataLoader()
    resources_df = loader.get_available_resources()
    incidents_df = loader.get_high_priority_incidents()
    map_nodes_df = loader.load_map_nodes()
    
    print("Creating graph optimizer...")
    optimizer = create_graph_optimizer(map_nodes_df)
    
    print("Optimizing resource allocation (minimize response time)...")
    allocations_time = optimizer.optimize_resource_allocation(
        resources_df, incidents_df, 'minimize_response_time'
    )
    
    print(f"\nFound {len(allocations_time)} allocations (response time optimization):")
    for allocation in allocations_time[:5]:  # Show first 5
        print(f"  {allocation['resource_id']} -> {allocation['incident_id']}, "
              f"Time: {allocation['estimated_response_time']:.2f}min")
    
    print("\nOptimizing resource allocation (maximize coverage)...")
    allocations_coverage = optimizer.optimize_resource_allocation(
        resources_df, incidents_df, 'maximize_coverage'
    )
    
    print(f"\nFound {len(allocations_coverage)} allocations (coverage optimization):")
    for allocation in allocations_coverage[:5]:  # Show first 5
        print(f"  {allocation['resource_id']} -> {allocation['incident_id']}, "
              f"Time: {allocation['estimated_response_time']:.2f}min")
    
    # Evaluate both strategies
    print("\nEvaluating allocation quality...")
    quality_time = optimizer.evaluate_allocation_quality(allocations_time, resources_df, incidents_df)
    quality_coverage = optimizer.evaluate_allocation_quality(allocations_coverage, resources_df, incidents_df)
    
    print(f"\nResponse time optimization quality: {quality_time}")
    print(f"Coverage optimization quality: {quality_coverage}")
