"""
Linear Programming Baseline Allocator using OR-Tools
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from ortools.linear_solver import pywraplp
import math


class LinearProgrammingAllocator:
    """
    Linear Programming approach for optimal resource allocation
    """
    
    def __init__(self, solver_type: str = 'SCIP'):
        """
        Initialize LP allocator
        
        Args:
            solver_type: Type of solver to use ('SCIP', 'CBC', 'GLOP')
        """
        self.solver_type = solver_type
        self.solver = None
    
    def optimize_allocation(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame,
                          objective: str = 'minimize_response_time') -> List[Dict]:
        """
        Solve resource allocation as linear programming problem
        
        Args:
            resources_df: Available resources DataFrame
            incidents_df: Active incidents DataFrame
            objective: Optimization objective
            
        Returns:
            List of optimal allocation recommendations
        """
        available_resources = resources_df[resources_df['is_available']].copy()
        
        if len(available_resources) == 0 or len(incidents_df) == 0:
            return []
        
        # Create solver
        if self.solver_type == 'SCIP':
            self.solver = pywraplp.Solver.CreateSolver('SCIP')
        elif self.solver_type == 'CBC':
            self.solver = pywraplp.Solver.CreateSolver('CBC')
        else:
            self.solver = pywraplp.Solver.CreateSolver('GLOP')
        
        if not self.solver:
            print("Solver not available, falling back to greedy allocation")
            return self._greedy_allocation(available_resources, incidents_df)
        
        return self._solve_assignment_problem(available_resources, incidents_df, objective)
    
    def _solve_assignment_problem(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame,
                                 objective: str) -> List[Dict]:
        """
        Solve the assignment problem using linear programming
        
        Args:
            resources_df: Available resources
            incidents_df: Active incidents
            objective: Optimization objective
            
        Returns:
            List of allocation recommendations
        """
        n_resources = len(resources_df)
        n_incidents = len(incidents_df)
        
        # Decision variables: x[i][j] = 1 if resource i is assigned to incident j
        x = {}
        for i in range(n_resources):
            for j in range(n_incidents):
                x[i, j] = self.solver.IntVar(0, 1, f'x[{i},{j}]')
        
        # Calculate cost matrix (response times)
        cost_matrix = self._calculate_cost_matrix(resources_df, incidents_df, objective)
        
        # Objective function
        if objective == 'minimize_response_time':
            # Minimize total weighted response time
            self.solver.Minimize(
                self.solver.Sum([cost_matrix[i][j] * x[i, j] 
                               for i in range(n_resources) 
                               for j in range(n_incidents)])
            )
        elif objective == 'maximize_coverage':
            # Maximize number of incidents covered (minimize negative coverage)
            self.solver.Minimize(
                self.solver.Sum([-1 * x[i, j] 
                               for i in range(n_resources) 
                               for j in range(n_incidents)])
            )
        
        # Constraints
        
        # 1. Each resource can be assigned to at most one incident
        for i in range(n_resources):
            self.solver.Add(
                self.solver.Sum([x[i, j] for j in range(n_incidents)]) <= 1
            )
        
        # 2. Each incident can be assigned at most one resource (of each type needed)
        for j in range(n_incidents):
            incident = incidents_df.iloc[j]
            resources_needed = incident.get('parsed_resources_needed', {})
            
            # For each resource type needed by the incident
            for resource_type, needed_count in resources_needed.items():
                # Get resources of this type
                type_resources = resources_df[resources_df['resource_type'] == resource_type]
                type_indices = [resources_df.index[resources_df['resource_id'] == res_id].tolist()[0] 
                              for res_id in type_resources['resource_id'] 
                              if resources_df.index[resources_df['resource_id'] == res_id].tolist()]
                
                if type_indices:
                    # Limit assignment to needed count for this type
                    self.solver.Add(
                        self.solver.Sum([x[i, j] for i in range(n_resources) 
                                       if i in type_indices]) <= min(needed_count, len(type_indices))
                    )
        
        # 3. Priority constraints - higher priority incidents should be more likely to get resources
        # This is handled through the cost matrix weighting
        
        # Solve the problem
        status = self.solver.Solve()
        
        allocations = []
        if status == pywraplp.Solver.OPTIMAL:
            # Extract solution
            for i in range(n_resources):
                for j in range(n_incidents):
                    if x[i, j].solution_value() > 0.5:  # Binary variable should be 0 or 1
                        resource = resources_df.iloc[i]
                        incident = incidents_df.iloc[j]
                        
                        allocation = {
                            'resource_id': resource['resource_id'],
                            'resource_type': resource['resource_type'],
                            'incident_id': incident['incident_id'],
                            'incident_type': incident['incident_type'],
                            'estimated_response_time': cost_matrix[i][j],
                            'allocation_method': 'linear_programming',
                            'confidence': 0.95,
                            'solver_status': 'optimal'
                        }
                        allocations.append(allocation)
        
        elif status == pywraplp.Solver.FEASIBLE:
            print("Found feasible solution (not optimal)")
            # Extract feasible solution
            for i in range(n_resources):
                for j in range(n_incidents):
                    if x[i, j].solution_value() > 0.5:
                        resource = resources_df.iloc[i]
                        incident = incidents_df.iloc[j]
                        
                        allocation = {
                            'resource_id': resource['resource_id'],
                            'resource_type': resource['resource_type'],
                            'incident_id': incident['incident_id'],
                            'incident_type': incident['incident_type'],
                            'estimated_response_time': cost_matrix[i][j],
                            'allocation_method': 'linear_programming',
                            'confidence': 0.85,
                            'solver_status': 'feasible'
                        }
                        allocations.append(allocation)
        else:
            print("No solution found, falling back to greedy approach")
            return self._greedy_allocation(resources_df, incidents_df)
        
        return allocations
    
    def _calculate_cost_matrix(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame,
                             objective: str) -> np.ndarray:
        """
        Calculate cost matrix for optimization
        
        Args:
            resources_df: Resources DataFrame
            incidents_df: Incidents DataFrame
            objective: Optimization objective
            
        Returns:
            Cost matrix as numpy array
        """
        n_resources = len(resources_df)
        n_incidents = len(incidents_df)
        cost_matrix = np.zeros((n_resources, n_incidents))
        
        for i, (_, resource) in enumerate(resources_df.iterrows()):
            for j, (_, incident) in enumerate(incidents_df.iterrows()):
                # Calculate base distance and time
                distance = math.sqrt(
                    (resource['current_x'] - incident['location_x']) ** 2 +
                    (resource['current_y'] - incident['location_y']) ** 2
                )
                
                # Base response time
                response_time = (distance / resource['speed_kmh']) * 60  # minutes
                
                # Apply objective-specific weighting
                if objective == 'minimize_response_time':
                    # Weight by priority (higher priority = lower cost multiplier)
                    priority_weight = incident['priority']
                    severity_weight = incident.get('severity_score', 1)
                    
                    # Higher priority and severity increase urgency (lower weight)
                    cost = response_time * priority_weight / severity_weight
                    
                    # Check resource-incident compatibility
                    resources_needed = incident.get('parsed_resources_needed', {})
                    if resource['resource_type'] not in resources_needed:
                        cost *= 2  # Penalty for type mismatch
                    
                elif objective == 'maximize_coverage':
                    # Cost based on coverage importance
                    affected_people = incident.get('affected_people', 1)
                    severity_score = incident.get('severity_score', 1)
                    
                    # Lower cost for high-impact incidents
                    importance = affected_people * severity_score
                    cost = response_time / importance
                
                else:
                    cost = response_time
                
                cost_matrix[i][j] = cost
        
        return cost_matrix
    
    def _greedy_allocation(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame) -> List[Dict]:
        """
        Fallback greedy allocation when LP solver fails
        
        Args:
            resources_df: Available resources
            incidents_df: Active incidents
            
        Returns:
            List of allocation recommendations
        """
        allocations = []
        available_resources = resources_df.copy()
        remaining_incidents = incidents_df.sort_values('priority').copy()
        
        for _, incident in remaining_incidents.iterrows():
            if len(available_resources) == 0:
                break
            
            # Find nearest available resource of appropriate type
            resources_needed = incident.get('parsed_resources_needed', {})
            best_resource = None
            min_cost = float('inf')
            
            for _, resource in available_resources.iterrows():
                # Prefer matching resource types
                type_match = resource['resource_type'] in resources_needed
                
                # Calculate cost
                distance = math.sqrt(
                    (resource['current_x'] - incident['location_x']) ** 2 +
                    (resource['current_y'] - incident['location_y']) ** 2
                )
                response_time = (distance / resource['speed_kmh']) * 60
                
                cost = response_time
                if not type_match:
                    cost *= 2  # Penalty for type mismatch
                
                if cost < min_cost:
                    min_cost = cost
                    best_resource = resource
            
            if best_resource is not None:
                allocation = {
                    'resource_id': best_resource['resource_id'],
                    'resource_type': best_resource['resource_type'],
                    'incident_id': incident['incident_id'],
                    'incident_type': incident['incident_type'],
                    'estimated_response_time': min_cost,
                    'allocation_method': 'greedy_fallback',
                    'confidence': 0.70
                }
                allocations.append(allocation)
                
                # Remove allocated resource
                available_resources = available_resources[
                    available_resources['resource_id'] != best_resource['resource_id']
                ]
        
        return allocations
    
    def evaluate_solution_quality(self, allocations: List[Dict], 
                                 resources_df: pd.DataFrame, 
                                 incidents_df: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate quality of LP solution
        
        Args:
            allocations: List of allocations
            resources_df: Resources DataFrame
            incidents_df: Incidents DataFrame
            
        Returns:
            Dictionary with solution quality metrics
        """
        if not allocations:
            return {
                'objective_value': float('inf'),
                'resource_utilization': 0.0,
                'incident_coverage': 0.0,
                'average_response_time': float('inf'),
                'priority_satisfaction': 0.0
            }
        
        # Calculate metrics
        response_times = [alloc['estimated_response_time'] for alloc in allocations]
        allocated_resources = len(allocations)
        available_resources = len(resources_df[resources_df['is_available']])
        
        # Resource utilization
        utilization = allocated_resources / available_resources if available_resources > 0 else 0
        
        # Incident coverage
        allocated_incident_ids = {alloc['incident_id'] for alloc in allocations}
        coverage = len(allocated_incident_ids) / len(incidents_df) if len(incidents_df) > 0 else 0
        
        # Priority satisfaction (average priority of covered incidents)
        covered_incidents = incidents_df[incidents_df['incident_id'].isin(allocated_incident_ids)]
        if len(covered_incidents) > 0:
            # Lower priority number = higher priority, so inverse for satisfaction score
            priority_satisfaction = 5.0 / covered_incidents['priority'].mean()
        else:
            priority_satisfaction = 0.0
        
        return {
            'objective_value': sum(response_times),
            'resource_utilization': utilization,
            'incident_coverage': coverage,
            'average_response_time': np.mean(response_times),
            'priority_satisfaction': priority_satisfaction
        }


class MultiObjectiveOptimizer:
    """
    Multi-objective optimization combining multiple criteria
    """
    
    def __init__(self):
        self.lp_allocator = LinearProgrammingAllocator()
    
    def optimize_multi_objective(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame,
                               weights: Dict[str, float] = None) -> List[Dict]:
        """
        Optimize allocation considering multiple objectives
        
        Args:
            resources_df: Available resources
            incidents_df: Active incidents
            weights: Weights for different objectives
            
        Returns:
            List of allocation recommendations
        """
        if weights is None:
            weights = {
                'response_time': 0.4,
                'priority': 0.3,
                'coverage': 0.2,
                'resource_efficiency': 0.1
            }
        
        available_resources = resources_df[resources_df['is_available']].copy()
        
        if len(available_resources) == 0 or len(incidents_df) == 0:
            return []
        
        # Create solver
        solver = pywraplp.Solver.CreateSolver('SCIP')
        if not solver:
            return self.lp_allocator._greedy_allocation(available_resources, incidents_df)
        
        n_resources = len(available_resources)
        n_incidents = len(incidents_df)
        
        # Decision variables
        x = {}
        for i in range(n_resources):
            for j in range(n_incidents):
                x[i, j] = solver.IntVar(0, 1, f'x[{i},{j}]')
        
        # Calculate multi-objective cost matrix
        cost_matrix = self._calculate_multi_objective_costs(
            available_resources, incidents_df, weights
        )
        
        # Objective: minimize weighted sum of all objectives
        solver.Minimize(
            solver.Sum([cost_matrix[i][j] * x[i, j] 
                       for i in range(n_resources) 
                       for j in range(n_incidents)])
        )
        
        # Constraints
        # Each resource assigned at most once
        for i in range(n_resources):
            solver.Add(solver.Sum([x[i, j] for j in range(n_incidents)]) <= 1)
        
        # Resource type constraints
        for j in range(n_incidents):
            incident = incidents_df.iloc[j]
            resources_needed = incident.get('parsed_resources_needed', {})
            
            for resource_type, needed_count in resources_needed.items():
                type_indices = []
                for i, (_, resource) in enumerate(available_resources.iterrows()):
                    if resource['resource_type'] == resource_type:
                        type_indices.append(i)
                
                if type_indices:
                    solver.Add(
                        solver.Sum([x[i, j] for i in type_indices]) <= min(needed_count, len(type_indices))
                    )
        
        # Solve
        status = solver.Solve()
        
        allocations = []
        if status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
            for i in range(n_resources):
                for j in range(n_incidents):
                    if x[i, j].solution_value() > 0.5:
                        resource = available_resources.iloc[i]
                        incident = incidents_df.iloc[j]
                        
                        # Calculate actual response time for reporting
                        distance = math.sqrt(
                            (resource['current_x'] - incident['location_x']) ** 2 +
                            (resource['current_y'] - incident['location_y']) ** 2
                        )
                        response_time = (distance / resource['speed_kmh']) * 60
                        
                        allocation = {
                            'resource_id': resource['resource_id'],
                            'resource_type': resource['resource_type'],
                            'incident_id': incident['incident_id'],
                            'incident_type': incident['incident_type'],
                            'estimated_response_time': response_time,
                            'allocation_method': 'multi_objective_lp',
                            'confidence': 0.90 if status == pywraplp.Solver.OPTIMAL else 0.80,
                            'solver_status': 'optimal' if status == pywraplp.Solver.OPTIMAL else 'feasible'
                        }
                        allocations.append(allocation)
        else:
            return self.lp_allocator._greedy_allocation(available_resources, incidents_df)
        
        return allocations
    
    def _calculate_multi_objective_costs(self, resources_df: pd.DataFrame, 
                                       incidents_df: pd.DataFrame,
                                       weights: Dict[str, float]) -> np.ndarray:
        """
        Calculate cost matrix considering multiple objectives
        
        Args:
            resources_df: Resources DataFrame
            incidents_df: Incidents DataFrame
            weights: Objective weights
            
        Returns:
            Multi-objective cost matrix
        """
        n_resources = len(resources_df)
        n_incidents = len(incidents_df)
        
        # Initialize component cost matrices
        time_costs = np.zeros((n_resources, n_incidents))
        priority_costs = np.zeros((n_resources, n_incidents))
        coverage_costs = np.zeros((n_resources, n_incidents))
        efficiency_costs = np.zeros((n_resources, n_incidents))
        
        for i, (_, resource) in enumerate(resources_df.iterrows()):
            for j, (_, incident) in enumerate(incidents_df.iterrows()):
                # Response time cost
                distance = math.sqrt(
                    (resource['current_x'] - incident['location_x']) ** 2 +
                    (resource['current_y'] - incident['location_y']) ** 2
                )
                response_time = (distance / resource['speed_kmh']) * 60
                time_costs[i][j] = response_time
                
                # Priority cost (lower for higher priority)
                priority_costs[i][j] = incident['priority']
                
                # Coverage cost (based on affected people and severity)
                affected = incident.get('affected_people', 1)
                severity = incident.get('severity_score', 1)
                coverage_costs[i][j] = 1.0 / (affected * severity)
                
                # Efficiency cost (type matching bonus)
                resources_needed = incident.get('parsed_resources_needed', {})
                if resource['resource_type'] in resources_needed:
                    efficiency_costs[i][j] = 0.5
                else:
                    efficiency_costs[i][j] = 2.0
        
        # Normalize costs to [0, 1] range
        time_costs = self._normalize_matrix(time_costs)
        priority_costs = self._normalize_matrix(priority_costs)
        coverage_costs = self._normalize_matrix(coverage_costs)
        efficiency_costs = self._normalize_matrix(efficiency_costs)
        
        # Combine with weights
        combined_costs = (
            weights.get('response_time', 0.4) * time_costs +
            weights.get('priority', 0.3) * priority_costs +
            weights.get('coverage', 0.2) * coverage_costs +
            weights.get('resource_efficiency', 0.1) * efficiency_costs
        )
        
        return combined_costs
    
    def _normalize_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Normalize matrix to [0, 1] range"""
        min_val = matrix.min()
        max_val = matrix.max()
        if max_val > min_val:
            return (matrix - min_val) / (max_val - min_val)
        else:
            return np.zeros_like(matrix)


if __name__ == "__main__":
    # Test the linear programming allocator
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    
    from data.data_loader import DataLoader
    
    loader = DataLoader()
    resources_df = loader.get_available_resources()
    incidents_df = loader.get_high_priority_incidents()
    
    print("Testing Linear Programming Allocator...")
    
    # Test single-objective LP
    lp_allocator = LinearProgrammingAllocator()
    
    print("\n1. Minimizing response time...")
    allocations_time = lp_allocator.optimize_allocation(
        resources_df, incidents_df, 'minimize_response_time'
    )
    
    print(f"Found {len(allocations_time)} allocations:")
    for allocation in allocations_time[:5]:
        print(f"  {allocation['resource_id']} -> {allocation['incident_id']}, "
              f"Time: {allocation['estimated_response_time']:.2f}min")
    
    # Evaluate solution
    quality = lp_allocator.evaluate_solution_quality(allocations_time, resources_df, incidents_df)
    print(f"\nSolution quality: {quality}")
    
    # Test multi-objective optimization
    print("\n2. Multi-objective optimization...")
    multi_optimizer = MultiObjectiveOptimizer()
    
    allocations_multi = multi_optimizer.optimize_multi_objective(
        resources_df, incidents_df
    )
    
    print(f"Found {len(allocations_multi)} multi-objective allocations:")
    for allocation in allocations_multi[:5]:
        print(f"  {allocation['resource_id']} -> {allocation['incident_id']}, "
              f"Time: {allocation['estimated_response_time']:.2f}min")
