"""
Emergency Scenario Simulation Engine
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import random
from datetime import datetime, timedelta
import json
import copy


class EmergencyScenario:
    """
    Represents a single emergency scenario for simulation
    """
    
    def __init__(self, scenario_id: str, scenario_type: str, duration_minutes: int = 60):
        """
        Initialize emergency scenario
        
        Args:
            scenario_id: Unique identifier for scenario
            scenario_type: Type of scenario (riot, terror_attack, natural_disaster, etc.)
            duration_minutes: Simulation duration in minutes
        """
        self.scenario_id = scenario_id
        self.scenario_type = scenario_type
        self.duration_minutes = duration_minutes
        self.current_time = 0
        
        # Scenario parameters
        self.initial_incidents = []
        self.dynamic_incidents = []  # Incidents that appear during simulation
        self.initial_resources = []
        
        # Simulation state
        self.active_incidents = []
        self.resolved_incidents = []
        self.resource_states = {}
        self.allocation_history = []
        
        # Performance metrics
        self.metrics = {
            'total_response_time': 0.0,
            'incidents_resolved': 0,
            'incidents_failed': 0,
            'resource_utilization': {},
            'coverage_score': 0.0,
            'priority_satisfaction': 0.0
        }
    
    def add_initial_incident(self, incident: Dict):
        """Add incident that exists at start of scenario"""
        self.initial_incidents.append(incident)
    
    def add_dynamic_incident(self, incident: Dict, spawn_time: int):
        """Add incident that appears during simulation"""
        incident['spawn_time'] = spawn_time
        self.dynamic_incidents.append(incident)
    
    def set_resources(self, resources: List[Dict]):
        """Set initial resource configuration"""
        self.initial_resources = resources
        # Initialize resource states
        for resource in resources:
            self.resource_states[resource['resource_id']] = {
                'current_x': resource['current_x'],
                'current_y': resource['current_y'],
                'is_available': resource.get('is_available', True),
                'assigned_incident': None,
                'task_completion_time': None,
                'total_assignments': 0,
                'total_travel_time': 0.0
            }


class SimulationEngine:
    """
    Main simulation engine for emergency scenarios
    """
    
    def __init__(self, map_bounds: Tuple[float, float, float, float] = (5.0, 30.0, 10.0, 35.0)):
        """
        Initialize simulation engine
        
        Args:
            map_bounds: (min_x, max_x, min_y, max_y) coordinates for simulation area
        """
        self.map_bounds = map_bounds
        self.scenarios = {}
        self.results_history = []
    
    def create_scenario(self, scenario_type: str, complexity: str = 'medium') -> EmergencyScenario:
        """
        Create a new emergency scenario
        
        Args:
            scenario_type: Type of emergency scenario
            complexity: Complexity level ('low', 'medium', 'high')
            
        Returns:
            Created EmergencyScenario instance
        """
        scenario_id = f"{scenario_type}_{complexity}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if scenario_type == 'riot':
            return self._create_riot_scenario(scenario_id, complexity)
        elif scenario_type == 'terror_attack':
            return self._create_terror_scenario(scenario_id, complexity)
        elif scenario_type == 'natural_disaster':
            return self._create_disaster_scenario(scenario_id, complexity)
        elif scenario_type == 'mass_gathering':
            return self._create_mass_gathering_scenario(scenario_id, complexity)
        elif scenario_type == 'multi_incident':
            return self._create_multi_incident_scenario(scenario_id, complexity)
        else:
            return self._create_generic_scenario(scenario_id, complexity)
    
    def _create_riot_scenario(self, scenario_id: str, complexity: str) -> EmergencyScenario:
        """Create riot scenario with escalating incidents"""
        scenario = EmergencyScenario(scenario_id, 'riot', duration_minutes=90)
        
        # Initial riot location
        riot_center = self._random_location()
        
        # Initial riot incident
        initial_riot = {
            'incident_id': f'RIOT_{scenario_id}_001',
            'incident_type': 'riot',
            'location_x': riot_center[0],
            'location_y': riot_center[1],
            'severity': 'high',
            'severity_score': 3,
            'priority': 1,
            'affected_people': 150 if complexity == 'low' else 300 if complexity == 'medium' else 500,
            'resources_needed': 'police:3|ambulance:1|drone:1',
            'parsed_resources_needed': {'police': 3, 'ambulance': 1, 'drone': 1},
            'estimated_duration': 45
        }
        scenario.add_initial_incident(initial_riot)
        
        # Add escalation incidents
        if complexity in ['medium', 'high']:
            # Secondary riot locations
            for i in range(1 if complexity == 'medium' else 2):
                secondary_location = self._nearby_location(riot_center, radius=5.0)
                secondary_riot = {
                    'incident_id': f'RIOT_{scenario_id}_{i+2:03d}',
                    'incident_type': 'riot',
                    'location_x': secondary_location[0],
                    'location_y': secondary_location[1],
                    'severity': 'medium',
                    'severity_score': 2,
                    'priority': 2,
                    'affected_people': 100,
                    'resources_needed': 'police:2|ambulance:1',
                    'parsed_resources_needed': {'police': 2, 'ambulance': 1},
                    'estimated_duration': 30
                }
                scenario.add_dynamic_incident(secondary_riot, spawn_time=15 + i*10)
        
        # Add medical emergencies from riot
        for i in range(2 if complexity == 'low' else 3 if complexity == 'medium' else 5):
            medical_location = self._nearby_location(riot_center, radius=3.0)
            medical_incident = {
                'incident_id': f'MED_{scenario_id}_{i+1:03d}',
                'incident_type': 'medical_emergency',
                'location_x': medical_location[0],
                'location_y': medical_location[1],
                'severity': 'high',
                'severity_score': 3,
                'priority': 1,
                'affected_people': 1,
                'resources_needed': 'ambulance:1',
                'parsed_resources_needed': {'ambulance': 1},
                'estimated_duration': 20
            }
            scenario.add_dynamic_incident(medical_incident, spawn_time=10 + i*5)
        
        return scenario
    
    def _create_terror_scenario(self, scenario_id: str, complexity: str) -> EmergencyScenario:
        """Create terror attack scenario"""
        scenario = EmergencyScenario(scenario_id, 'terror_attack', duration_minutes=120)
        
        # Main attack location
        attack_location = self._random_location()
        
        # Primary terror incident
        terror_incident = {
            'incident_id': f'TERROR_{scenario_id}_001',
            'incident_type': 'terror_threat',
            'location_x': attack_location[0],
            'location_y': attack_location[1],
            'severity': 'critical',
            'severity_score': 4,
            'priority': 1,
            'affected_people': 200 if complexity == 'low' else 400 if complexity == 'medium' else 800,
            'resources_needed': 'police:5|ambulance:4|drone:3',
            'parsed_resources_needed': {'police': 5, 'ambulance': 4, 'drone': 3},
            'estimated_duration': 90
        }
        scenario.add_initial_incident(terror_incident)
        
        # Secondary suspicious activities
        if complexity in ['medium', 'high']:
            for i in range(2 if complexity == 'medium' else 4):
                suspicious_location = self._random_location()
                suspicious_incident = {
                    'incident_id': f'SUSP_{scenario_id}_{i+1:03d}',
                    'incident_type': 'suspicious_activity',
                    'location_x': suspicious_location[0],
                    'location_y': suspicious_location[1],
                    'severity': 'medium',
                    'severity_score': 2,
                    'priority': 2,
                    'affected_people': 0,
                    'resources_needed': 'police:1|drone:1',
                    'parsed_resources_needed': {'police': 1, 'drone': 1},
                    'estimated_duration': 15
                }
                scenario.add_dynamic_incident(suspicious_incident, spawn_time=5 + i*8)
        
        return scenario
    
    def _create_disaster_scenario(self, scenario_id: str, complexity: str) -> EmergencyScenario:
        """Create natural disaster scenario"""
        scenario = EmergencyScenario(scenario_id, 'natural_disaster', duration_minutes=180)
        
        # Disaster center
        disaster_center = self._random_location()
        
        # Main disaster incident
        disaster_incident = {
            'incident_id': f'DISASTER_{scenario_id}_001',
            'incident_type': 'natural_disaster',
            'location_x': disaster_center[0],
            'location_y': disaster_center[1],
            'severity': 'critical',
            'severity_score': 4,
            'priority': 1,
            'affected_people': 500 if complexity == 'low' else 1000 if complexity == 'medium' else 2000,
            'resources_needed': 'police:4|ambulance:6|drone:2',
            'parsed_resources_needed': {'police': 4, 'ambulance': 6, 'drone': 2},
            'estimated_duration': 120
        }
        scenario.add_initial_incident(disaster_incident)
        
        # Cascading incidents
        cascade_count = 3 if complexity == 'low' else 6 if complexity == 'medium' else 10
        for i in range(cascade_count):
            cascade_location = self._nearby_location(disaster_center, radius=8.0)
            incident_types = ['fire', 'medical_emergency', 'traffic_accident', 'chemical_spill']
            incident_type = random.choice(incident_types)
            
            cascade_incident = {
                'incident_id': f'CASCADE_{scenario_id}_{i+1:03d}',
                'incident_type': incident_type,
                'location_x': cascade_location[0],
                'location_y': cascade_location[1],
                'severity': random.choice(['medium', 'high']),
                'severity_score': random.choice([2, 3]),
                'priority': random.choice([2, 3]),
                'affected_people': random.randint(1, 50),
                'resources_needed': self._get_resources_for_incident_type(incident_type),
                'parsed_resources_needed': self._parse_resources_string(
                    self._get_resources_for_incident_type(incident_type)
                ),
                'estimated_duration': random.randint(15, 60)
            }
            scenario.add_dynamic_incident(cascade_incident, spawn_time=random.randint(5, 90))
        
        return scenario
    
    def _create_mass_gathering_scenario(self, scenario_id: str, complexity: str) -> EmergencyScenario:
        """Create mass gathering scenario"""
        scenario = EmergencyScenario(scenario_id, 'mass_gathering', duration_minutes=120)
        
        # Gathering location
        gathering_center = self._random_location()
        
        # Main gathering incident
        gathering_incident = {
            'incident_id': f'GATHER_{scenario_id}_001',
            'incident_type': 'mass_gathering',
            'location_x': gathering_center[0],
            'location_y': gathering_center[1],
            'severity': 'medium',
            'severity_score': 2,
            'priority': 2,
            'affected_people': 1000 if complexity == 'low' else 2000 if complexity == 'medium' else 5000,
            'resources_needed': 'police:3|ambulance:2|drone:2',
            'parsed_resources_needed': {'police': 3, 'ambulance': 2, 'drone': 2},
            'estimated_duration': 90
        }
        scenario.add_initial_incident(gathering_incident)
        
        # Random incidents at gathering
        incident_count = 2 if complexity == 'low' else 4 if complexity == 'medium' else 7
        for i in range(incident_count):
            incident_location = self._nearby_location(gathering_center, radius=2.0)
            incident_types = ['medical_emergency', 'crowd_control', 'vandalism']
            incident_type = random.choice(incident_types)
            
            random_incident = {
                'incident_id': f'GATHER_SUB_{scenario_id}_{i+1:03d}',
                'incident_type': incident_type,
                'location_x': incident_location[0],
                'location_y': incident_location[1],
                'severity': random.choice(['low', 'medium']),
                'severity_score': random.choice([1, 2]),
                'priority': random.choice([2, 3]),
                'affected_people': random.randint(1, 20),
                'resources_needed': self._get_resources_for_incident_type(incident_type),
                'parsed_resources_needed': self._parse_resources_string(
                    self._get_resources_for_incident_type(incident_type)
                ),
                'estimated_duration': random.randint(10, 30)
            }
            scenario.add_dynamic_incident(random_incident, spawn_time=random.randint(10, 80))
        
        return scenario
    
    def _create_multi_incident_scenario(self, scenario_id: str, complexity: str) -> EmergencyScenario:
        """Create multiple simultaneous incidents scenario"""
        scenario = EmergencyScenario(scenario_id, 'multi_incident', duration_minutes=90)
        
        # Multiple simultaneous incidents
        incident_count = 3 if complexity == 'low' else 5 if complexity == 'medium' else 8
        incident_types = ['robbery', 'fire', 'traffic_accident', 'medical_emergency', 'vandalism']
        
        for i in range(incident_count):
            location = self._random_location()
            incident_type = random.choice(incident_types)
            severity = random.choice(['low', 'medium', 'high'])
            
            incident = {
                'incident_id': f'MULTI_{scenario_id}_{i+1:03d}',
                'incident_type': incident_type,
                'location_x': location[0],
                'location_y': location[1],
                'severity': severity,
                'severity_score': 1 if severity == 'low' else 2 if severity == 'medium' else 3,
                'priority': random.choice([1, 2, 3]),
                'affected_people': random.randint(1, 30),
                'resources_needed': self._get_resources_for_incident_type(incident_type),
                'parsed_resources_needed': self._parse_resources_string(
                    self._get_resources_for_incident_type(incident_type)
                ),
                'estimated_duration': random.randint(15, 45)
            }
            
            if i < 2:  # First 2 incidents start immediately
                scenario.add_initial_incident(incident)
            else:  # Rest appear during simulation
                scenario.add_dynamic_incident(incident, spawn_time=random.randint(5, 40))
        
        return scenario
    
    def _create_generic_scenario(self, scenario_id: str, complexity: str) -> EmergencyScenario:
        """Create generic scenario for testing"""
        return self._create_multi_incident_scenario(scenario_id, complexity)
    
    def run_simulation(self, scenario: EmergencyScenario, resources_df: pd.DataFrame,
                      allocator, allocation_method: str = 'ml') -> Dict[str, Any]:
        """
        Run complete simulation for a scenario
        
        Args:
            scenario: EmergencyScenario to simulate
            resources_df: Available resources DataFrame
            allocator: Resource allocation algorithm instance
            allocation_method: Method to use for allocation
            
        Returns:
            Dictionary with simulation results
        """
        # Initialize scenario
        scenario.active_incidents = copy.deepcopy(scenario.initial_incidents)
        scenario.resolved_incidents = []
        scenario.allocation_history = []
        scenario.current_time = 0
        
        # Set initial resources
        scenario.set_resources(resources_df.to_dict('records'))
        
        simulation_log = []
        
        # Main simulation loop
        for time_step in range(scenario.duration_minutes):
            scenario.current_time = time_step
            
            # Add new incidents that spawn at this time
            for dynamic_incident in scenario.dynamic_incidents:
                if dynamic_incident.get('spawn_time') == time_step:
                    incident_copy = copy.deepcopy(dynamic_incident)
                    scenario.active_incidents.append(incident_copy)
                    simulation_log.append({
                        'time': time_step,
                        'event': 'new_incident',
                        'incident_id': incident_copy['incident_id'],
                        'incident_type': incident_copy['incident_type']
                    })
            
            # Update resource states (complete tasks, make resources available)
            self._update_resource_states(scenario, time_step, simulation_log)
            
            # Get current resource allocation if there are active incidents
            if scenario.active_incidents:
                # Create DataFrames for current state
                current_resources_df = self._get_current_resources_df(scenario)
                current_incidents_df = pd.DataFrame(scenario.active_incidents)
                
                if len(current_resources_df) > 0 and len(current_incidents_df) > 0:
                    # Get allocation recommendation
                    allocations = self._get_allocations(
                        allocator, current_resources_df, current_incidents_df, allocation_method
                    )
                    
                    # Execute allocations
                    for allocation in allocations:
                        self._execute_allocation(scenario, allocation, time_step, simulation_log)
            
            # Update incident progress and resolve completed ones
            self._update_incident_states(scenario, time_step, simulation_log)
        
        # Calculate final metrics
        final_metrics = self._calculate_final_metrics(scenario)
        
        return {
            'scenario_id': scenario.scenario_id,
            'scenario_type': scenario.scenario_type,
            'duration_minutes': scenario.duration_minutes,
            'allocation_method': allocation_method,
            'metrics': final_metrics,
            'simulation_log': simulation_log,
            'allocation_history': scenario.allocation_history,
            'resolved_incidents': scenario.resolved_incidents,
            'failed_incidents': [inc for inc in scenario.active_incidents],
            'resource_utilization': self._calculate_resource_utilization(scenario)
        }
    
    def _update_resource_states(self, scenario: EmergencyScenario, time_step: int, 
                               simulation_log: List[Dict]):
        """Update resource states for current time step"""
        for resource_id, state in scenario.resource_states.items():
            if (state['task_completion_time'] is not None and 
                time_step >= state['task_completion_time']):
                
                # Task completed, make resource available
                state['is_available'] = True
                state['assigned_incident'] = None
                state['task_completion_time'] = None
                
                simulation_log.append({
                    'time': time_step,
                    'event': 'resource_available',
                    'resource_id': resource_id
                })
    
    def _update_incident_states(self, scenario: EmergencyScenario, time_step: int,
                               simulation_log: List[Dict]):
        """Update incident states and resolve completed ones"""
        resolved_incidents = []
        
        for incident in scenario.active_incidents[:]:  # Copy list for iteration
            # Check if incident has been worked on long enough
            if 'start_time' in incident:
                elapsed_time = time_step - incident['start_time']
                if elapsed_time >= incident.get('estimated_duration', 30):
                    # Incident resolved
                    incident['resolution_time'] = time_step
                    incident['total_response_time'] = elapsed_time
                    
                    resolved_incidents.append(incident)
                    scenario.resolved_incidents.append(incident)
                    scenario.active_incidents.remove(incident)
                    
                    simulation_log.append({
                        'time': time_step,
                        'event': 'incident_resolved',
                        'incident_id': incident['incident_id'],
                        'response_time': elapsed_time
                    })
    
    def _get_current_resources_df(self, scenario: EmergencyScenario) -> pd.DataFrame:
        """Get current resource states as DataFrame"""
        resources = []
        for resource in scenario.initial_resources:
            resource_id = resource['resource_id']
            state = scenario.resource_states[resource_id]
            
            resource_copy = resource.copy()
            resource_copy.update({
                'current_x': state['current_x'],
                'current_y': state['current_y'],
                'is_available': state['is_available']
            })
            resources.append(resource_copy)
        
        return pd.DataFrame(resources)
    
    def _get_allocations(self, allocator, resources_df: pd.DataFrame, 
                        incidents_df: pd.DataFrame, method: str) -> List[Dict]:
        """Get allocation recommendations from allocator"""
        try:
            if method == 'rl':
                return allocator.predict_allocation(resources_df, incidents_df)
            elif method == 'graph':
                return allocator.optimize_resource_allocation(resources_df, incidents_df)
            elif method == 'lp':
                return allocator.optimize_allocation(resources_df, incidents_df)
            else:
                # Default to greedy allocation
                return self._greedy_allocation(resources_df, incidents_df)
        except Exception as e:
            print(f"Allocation error: {e}")
            return self._greedy_allocation(resources_df, incidents_df)
    
    def _greedy_allocation(self, resources_df: pd.DataFrame, 
                          incidents_df: pd.DataFrame) -> List[Dict]:
        """Simple greedy allocation fallback"""
        allocations = []
        available_resources = resources_df[resources_df['is_available']].copy()
        priority_incidents = incidents_df.sort_values('priority').copy()
        
        for _, incident in priority_incidents.iterrows():
            if len(available_resources) == 0:
                break
            
            # Find closest available resource
            best_resource = None
            min_distance = float('inf')
            
            for _, resource in available_resources.iterrows():
                distance = np.sqrt(
                    (resource['current_x'] - incident['location_x']) ** 2 +
                    (resource['current_y'] - incident['location_y']) ** 2
                )
                
                if distance < min_distance:
                    min_distance = distance
                    best_resource = resource
            
            if best_resource is not None:
                allocations.append({
                    'resource_id': best_resource['resource_id'],
                    'incident_id': incident['incident_id'],
                    'estimated_response_time': (min_distance / best_resource['speed_kmh']) * 60
                })
                
                available_resources = available_resources[
                    available_resources['resource_id'] != best_resource['resource_id']
                ]
        
        return allocations
    
    def _execute_allocation(self, scenario: EmergencyScenario, allocation: Dict,
                           time_step: int, simulation_log: List[Dict]):
        """Execute a resource allocation"""
        resource_id = allocation['resource_id']
        incident_id = allocation['incident_id']
        
        # Update resource state
        resource_state = scenario.resource_states[resource_id]
        incident = next((inc for inc in scenario.active_incidents 
                        if inc['incident_id'] == incident_id), None)
        
        if incident and resource_state['is_available']:
            # Assign resource to incident
            resource_state['is_available'] = False
            resource_state['assigned_incident'] = incident_id
            resource_state['total_assignments'] += 1
            
            # Calculate travel time and task completion
            travel_time = allocation.get('estimated_response_time', 10)
            task_duration = incident.get('estimated_duration', 30)
            
            resource_state['task_completion_time'] = time_step + travel_time + task_duration
            resource_state['total_travel_time'] += travel_time
            
            # Update incident
            incident['assigned_resource'] = resource_id
            incident['start_time'] = time_step + travel_time
            
            # Record allocation
            allocation_record = allocation.copy()
            allocation_record['allocation_time'] = time_step
            scenario.allocation_history.append(allocation_record)
            
            simulation_log.append({
                'time': time_step,
                'event': 'allocation_executed',
                'resource_id': resource_id,
                'incident_id': incident_id,
                'travel_time': travel_time
            })
    
    def _calculate_final_metrics(self, scenario: EmergencyScenario) -> Dict[str, float]:
        """Calculate final performance metrics"""
        metrics = {
            'incidents_resolved': len(scenario.resolved_incidents),
            'incidents_failed': len(scenario.active_incidents),
            'total_incidents': len(scenario.resolved_incidents) + len(scenario.active_incidents),
            'resolution_rate': 0.0,
            'average_response_time': 0.0,
            'total_response_time': 0.0,
            'resource_efficiency': 0.0,
            'priority_satisfaction': 0.0
        }
        
        total_incidents = metrics['total_incidents']
        if total_incidents > 0:
            metrics['resolution_rate'] = metrics['incidents_resolved'] / total_incidents
        
        if scenario.resolved_incidents:
            response_times = [inc.get('total_response_time', 0) 
                            for inc in scenario.resolved_incidents]
            metrics['average_response_time'] = np.mean(response_times)
            metrics['total_response_time'] = sum(response_times)
            
            # Priority satisfaction (lower priority numbers = higher priority)
            priorities = [inc.get('priority', 3) for inc in scenario.resolved_incidents]
            metrics['priority_satisfaction'] = 5.0 / np.mean(priorities) if priorities else 0.0
        
        # Resource efficiency
        total_assignments = sum(state['total_assignments'] 
                              for state in scenario.resource_states.values())
        total_resources = len(scenario.resource_states)
        if total_resources > 0:
            metrics['resource_efficiency'] = total_assignments / total_resources
        
        return metrics
    
    def _calculate_resource_utilization(self, scenario: EmergencyScenario) -> Dict[str, Any]:
        """Calculate resource utilization statistics"""
        utilization = {}
        
        for resource in scenario.initial_resources:
            resource_id = resource['resource_id']
            state = scenario.resource_states[resource_id]
            
            utilization[resource_id] = {
                'resource_type': resource['resource_type'],
                'total_assignments': state['total_assignments'],
                'total_travel_time': state['total_travel_time'],
                'utilization_rate': min(1.0, state['total_assignments'] / 3.0)  # Assume 3 is max reasonable
            }
        
        return utilization
    
    def _random_location(self) -> Tuple[float, float]:
        """Generate random location within map bounds"""
        x = random.uniform(self.map_bounds[0], self.map_bounds[1])
        y = random.uniform(self.map_bounds[2], self.map_bounds[3])
        return (x, y)
    
    def _nearby_location(self, center: Tuple[float, float], radius: float) -> Tuple[float, float]:
        """Generate location near center point"""
        angle = random.uniform(0, 2 * np.pi)
        distance = random.uniform(0, radius)
        
        x = center[0] + distance * np.cos(angle)
        y = center[1] + distance * np.sin(angle)
        
        # Clamp to map bounds
        x = max(self.map_bounds[0], min(self.map_bounds[1], x))
        y = max(self.map_bounds[2], min(self.map_bounds[3], y))
        
        return (x, y)
    
    def _get_resources_for_incident_type(self, incident_type: str) -> str:
        """Get resource requirements for incident type"""
        resource_map = {
            'fire': 'ambulance:2|drone:1',
            'medical_emergency': 'ambulance:1',
            'traffic_accident': 'police:1|ambulance:1',
            'chemical_spill': 'ambulance:2|drone:1',
            'robbery': 'police:2',
            'vandalism': 'police:1',
            'crowd_control': 'police:2|drone:1'
        }
        return resource_map.get(incident_type, 'police:1')
    
    def _parse_resources_string(self, resources_str: str) -> Dict[str, int]:
        """Parse resource string to dictionary"""
        result = {}
        pairs = resources_str.split('|')
        for pair in pairs:
            if ':' in pair:
                resource_type, count = pair.split(':')
                result[resource_type.strip()] = int(count.strip())
        return result
    
    def compare_allocation_methods(self, scenario: EmergencyScenario, resources_df: pd.DataFrame,
                                  allocators: Dict[str, Any]) -> Dict[str, Dict]:
        """
        Compare different allocation methods on same scenario
        
        Args:
            scenario: Emergency scenario to test
            resources_df: Available resources
            allocators: Dictionary of {method_name: allocator_instance}
            
        Returns:
            Dictionary with results for each method
        """
        results = {}
        
        for method_name, allocator in allocators.items():
            print(f"Running simulation with {method_name}...")
            
            # Create fresh copy of scenario
            scenario_copy = copy.deepcopy(scenario)
            
            # Run simulation
            result = self.run_simulation(scenario_copy, resources_df, allocator, method_name)
            results[method_name] = result
            
            print(f"{method_name} - Resolved: {result['metrics']['incidents_resolved']}, "
                  f"Avg Response Time: {result['metrics']['average_response_time']:.2f}min")
        
        return results


if __name__ == "__main__":
    # Test simulation engine
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    
    from data.data_loader import DataLoader
    from models.linear_optimizer import LinearProgrammingAllocator
    
    # Load data
    loader = DataLoader()
    resources_df = loader.get_available_resources()
    
    # Create simulation engine
    sim_engine = SimulationEngine()
    
    # Create test scenarios
    print("Creating test scenarios...")
    scenarios = {
        'riot_medium': sim_engine.create_scenario('riot', 'medium'),
        'terror_low': sim_engine.create_scenario('terror_attack', 'low'),
        'disaster_high': sim_engine.create_scenario('natural_disaster', 'high')
    }
    
    # Test with linear programming allocator
    lp_allocator = LinearProgrammingAllocator()
    
    print("\nRunning simulations...")
    for scenario_name, scenario in scenarios.items():
        print(f"\n--- Testing {scenario_name} ---")
        result = sim_engine.run_simulation(scenario, resources_df, lp_allocator, 'lp')
        
        print(f"Results: {result['metrics']}")
        print(f"Allocations made: {len(result['allocation_history'])}")
        print(f"Resource utilization: {len([r for r in result['resource_utilization'].values() if r['total_assignments'] > 0])}/{len(result['resource_utilization'])}")
