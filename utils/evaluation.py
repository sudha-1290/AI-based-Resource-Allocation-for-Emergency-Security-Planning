"""
Performance Evaluation Utilities for Emergency Resource Allocation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json


class PerformanceEvaluator:
    """
    Performance evaluation class for resource allocation strategies
    """
    
    def __init__(self):
        """Initialize performance evaluator"""
        self.metrics_history = []
        self.comparison_results = {}
    
    def evaluate_allocation_quality(self, allocations: List[Dict], 
                                  resources_df: pd.DataFrame, 
                                  incidents_df: pd.DataFrame) -> Dict[str, float]:
        """
        Comprehensive evaluation of allocation quality
        
        Args:
            allocations: List of allocation decisions
            resources_df: Resources DataFrame
            incidents_df: Incidents DataFrame
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not allocations:
            return self._get_empty_metrics()
        
        metrics = {}
        
        # Basic metrics
        metrics['total_allocations'] = len(allocations)
        metrics['allocation_coverage'] = len(allocations) / len(incidents_df) if len(incidents_df) > 0 else 0.0
        
        # Response time metrics
        response_times = [alloc.get('estimated_response_time', 0) for alloc in allocations]
        metrics['avg_response_time'] = np.mean(response_times)
        metrics['median_response_time'] = np.median(response_times)
        metrics['max_response_time'] = max(response_times) if response_times else 0
        metrics['min_response_time'] = min(response_times) if response_times else 0
        metrics['response_time_std'] = np.std(response_times)
        
        # Resource utilization metrics
        allocated_resource_ids = [alloc['resource_id'] for alloc in allocations]
        available_resources = resources_df[resources_df['is_available']]
        
        metrics['resource_utilization'] = len(allocated_resource_ids) / len(available_resources) if len(available_resources) > 0 else 0
        
        # Priority satisfaction
        allocated_incident_ids = [alloc['incident_id'] for alloc in allocations]
        allocated_incidents = incidents_df[incidents_df['incident_id'].isin(allocated_incident_ids)]
        
        if len(allocated_incidents) > 0:
            # Lower priority number = higher priority
            avg_priority = allocated_incidents['priority'].mean()
            metrics['priority_satisfaction'] = 5.0 / avg_priority  # Normalize to 0-5 scale
            
            # Weighted priority satisfaction (by affected people)
            weights = allocated_incidents['affected_people'].fillna(1)
            weighted_priority = np.average(allocated_incidents['priority'], weights=weights)
            metrics['weighted_priority_satisfaction'] = 5.0 / weighted_priority
        else:
            metrics['priority_satisfaction'] = 0.0
            metrics['weighted_priority_satisfaction'] = 0.0
        
        # Severity handling
        if len(allocated_incidents) > 0:
            severity_scores = allocated_incidents['severity_score'].fillna(1)
            metrics['avg_severity_handled'] = severity_scores.mean()
            metrics['critical_incidents_handled'] = len(allocated_incidents[severity_scores >= 4])
            metrics['high_incidents_handled'] = len(allocated_incidents[severity_scores >= 3])
        else:
            metrics['avg_severity_handled'] = 0.0
            metrics['critical_incidents_handled'] = 0
            metrics['high_incidents_handled'] = 0
        
        # Resource type matching
        type_matches = 0
        for alloc in allocations:
            resource = resources_df[resources_df['resource_id'] == alloc['resource_id']]
            incident = incidents_df[incidents_df['incident_id'] == alloc['incident_id']]
            
            if len(resource) > 0 and len(incident) > 0:
                resource_type = resource.iloc[0]['resource_type']
                incident_resources_needed = incident.iloc[0].get('parsed_resources_needed', {})
                
                if resource_type in incident_resources_needed:
                    type_matches += 1
        
        metrics['type_matching_rate'] = type_matches / len(allocations) if allocations else 0.0
        
        # Confidence metrics
        confidence_scores = [alloc.get('confidence', 0.8) for alloc in allocations]
        metrics['avg_confidence'] = np.mean(confidence_scores)
        metrics['min_confidence'] = min(confidence_scores) if confidence_scores else 0
        
        # Geographic distribution
        allocated_resources = resources_df[resources_df['resource_id'].isin(allocated_resource_ids)]
        if len(allocated_resources) > 0:
            resource_positions = allocated_resources[['current_x', 'current_y']].values
            metrics['resource_spread_x'] = np.std(resource_positions[:, 0])
            metrics['resource_spread_y'] = np.std(resource_positions[:, 1])
        else:
            metrics['resource_spread_x'] = 0.0
            metrics['resource_spread_y'] = 0.0
        
        # Efficiency score (composite metric)
        metrics['efficiency_score'] = self._calculate_efficiency_score(metrics)
        
        return metrics
    
    def evaluate_simulation_results(self, simulation_results: Dict) -> Dict[str, Any]:
        """
        Evaluate results from simulation
        
        Args:
            simulation_results: Results from simulation run
            
        Returns:
            Enhanced evaluation metrics
        """
        base_metrics = simulation_results.get('metrics', {})
        
        evaluation = {
            'basic_metrics': base_metrics,
            'performance_grade': self._calculate_performance_grade(base_metrics),
            'strengths': self._identify_strengths(base_metrics),
            'weaknesses': self._identify_weaknesses(base_metrics),
            'recommendations': self._generate_recommendations(base_metrics)
        }
        
        # Resource efficiency analysis
        resource_utilization = simulation_results.get('resource_utilization', {})
        evaluation['resource_analysis'] = self._analyze_resource_efficiency(resource_utilization)
        
        # Timeline analysis
        if 'simulation_log' in simulation_results:
            evaluation['timeline_analysis'] = self._analyze_timeline(simulation_results['simulation_log'])
        
        return evaluation
    
    def compare_methods(self, method_results: Dict[str, Dict]) -> Dict[str, Any]:
        """
        Compare multiple allocation methods
        
        Args:
            method_results: Dictionary of method_name -> results
            
        Returns:
            Comparison analysis
        """
        comparison = {
            'method_rankings': {},
            'metric_comparison': {},
            'winner_by_metric': {},
            'overall_ranking': [],
            'statistical_significance': {}
        }
        
        # Extract metrics for each method
        method_metrics = {}
        for method_name, results in method_results.items():
            if 'metrics' in results:
                method_metrics[method_name] = results['metrics']
            else:
                # Assume results are direct metrics
                method_metrics[method_name] = results
        
        # Compare each metric
        key_metrics = [
            'resolution_rate', 'average_response_time', 'resource_efficiency', 
            'priority_satisfaction', 'incidents_resolved'
        ]
        
        for metric in key_metrics:
            if all(metric in method_metrics[method] for method in method_metrics):
                values = {method: method_metrics[method][metric] for method in method_metrics}
                
                # Determine best value (higher is better for most metrics, except response time)
                if metric == 'average_response_time':
                    best_method = min(values, key=values.get)
                else:
                    best_method = max(values, key=values.get)
                
                comparison['winner_by_metric'][metric] = best_method
                comparison['metric_comparison'][metric] = values
        
        # Overall ranking using weighted score
        method_scores = self._calculate_weighted_scores(method_metrics)
        comparison['overall_ranking'] = sorted(method_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Performance insights
        comparison['insights'] = self._generate_comparison_insights(method_results, comparison)
        
        return comparison
    
    def create_performance_report(self, evaluation_results: Dict) -> str:
        """
        Create a textual performance report
        
        Args:
            evaluation_results: Results from evaluation
            
        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 60)
        report.append("EMERGENCY RESOURCE ALLOCATION - PERFORMANCE REPORT")
        report.append("=" * 60)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        if 'basic_metrics' in evaluation_results:
            metrics = evaluation_results['basic_metrics']
            
            report.append("PERFORMANCE SUMMARY")
            report.append("-" * 20)
            report.append(f"Incidents Resolved: {metrics.get('incidents_resolved', 0)}")
            report.append(f"Resolution Rate: {metrics.get('resolution_rate', 0):.2%}")
            report.append(f"Average Response Time: {metrics.get('average_response_time', 0):.2f} minutes")
            report.append(f"Resource Efficiency: {metrics.get('resource_efficiency', 0):.2f}")
            report.append(f"Priority Satisfaction: {metrics.get('priority_satisfaction', 0):.2f}")
            report.append("")
            
            if 'performance_grade' in evaluation_results:
                grade = evaluation_results['performance_grade']
                report.append(f"OVERALL GRADE: {grade['letter']} ({grade['score']:.1f}/100)")
                report.append("")
        
        if 'strengths' in evaluation_results:
            report.append("STRENGTHS")
            report.append("-" * 10)
            for strength in evaluation_results['strengths']:
                report.append(f"• {strength}")
            report.append("")
        
        if 'weaknesses' in evaluation_results:
            report.append("AREAS FOR IMPROVEMENT")
            report.append("-" * 25)
            for weakness in evaluation_results['weaknesses']:
                report.append(f"• {weakness}")
            report.append("")
        
        if 'recommendations' in evaluation_results:
            report.append("RECOMMENDATIONS")
            report.append("-" * 15)
            for i, rec in enumerate(evaluation_results['recommendations'], 1):
                report.append(f"{i}. {rec}")
            report.append("")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def export_metrics(self, metrics: Dict, filepath: str, format: str = 'json'):
        """
        Export metrics to file
        
        Args:
            metrics: Metrics dictionary
            filepath: Output file path
            format: Export format ('json', 'csv')
        """
        if format == 'json':
            with open(filepath, 'w') as f:
                json.dump(metrics, f, indent=2, default=str)
        elif format == 'csv':
            # Flatten nested dictionaries for CSV
            flattened = self._flatten_dict(metrics)
            df = pd.DataFrame([flattened])
            df.to_csv(filepath, index=False)
    
    # Private helper methods
    
    def _get_empty_metrics(self) -> Dict[str, float]:
        """Get empty metrics for cases with no allocations"""
        return {
            'total_allocations': 0,
            'allocation_coverage': 0.0,
            'avg_response_time': float('inf'),
            'median_response_time': float('inf'),
            'max_response_time': float('inf'),
            'min_response_time': float('inf'),
            'response_time_std': 0.0,
            'resource_utilization': 0.0,
            'priority_satisfaction': 0.0,
            'weighted_priority_satisfaction': 0.0,
            'avg_severity_handled': 0.0,
            'critical_incidents_handled': 0,
            'high_incidents_handled': 0,
            'type_matching_rate': 0.0,
            'avg_confidence': 0.0,
            'min_confidence': 0.0,
            'resource_spread_x': 0.0,
            'resource_spread_y': 0.0,
            'efficiency_score': 0.0
        }
    
    def _calculate_efficiency_score(self, metrics: Dict[str, float]) -> float:
        """Calculate composite efficiency score"""
        # Weighted combination of key metrics
        weights = {
            'allocation_coverage': 0.25,
            'priority_satisfaction': 0.25,
            'type_matching_rate': 0.20,
            'resource_utilization': 0.15,
            'avg_confidence': 0.15
        }
        
        # Normalize response time (lower is better)
        response_time_score = max(0, 1 - (metrics.get('avg_response_time', 0) / 60.0))  # Normalize to 60 min max
        
        score = 0.0
        for metric, weight in weights.items():
            if metric in metrics:
                score += weight * metrics[metric]
        
        # Add response time component
        score = (score * 0.8) + (response_time_score * 0.2)
        
        return min(1.0, max(0.0, score))
    
    def _calculate_performance_grade(self, metrics: Dict) -> Dict[str, Any]:
        """Calculate letter grade based on metrics"""
        resolution_rate = metrics.get('resolution_rate', 0)
        response_time = metrics.get('average_response_time', float('inf'))
        resource_efficiency = metrics.get('resource_efficiency', 0)
        priority_satisfaction = metrics.get('priority_satisfaction', 0)
        
        # Calculate score out of 100
        score = 0.0
        
        # Resolution rate (30 points)
        score += min(30, resolution_rate * 30)
        
        # Response time (25 points) - penalty for high response times
        if response_time < float('inf'):
            time_score = max(0, 25 - (response_time / 2))  # Penalty increases with time
            score += min(25, time_score)
        
        # Resource efficiency (25 points)
        score += min(25, resource_efficiency * 25)
        
        # Priority satisfaction (20 points)
        score += min(20, (priority_satisfaction / 5.0) * 20)
        
        # Determine letter grade
        if score >= 90:
            letter = 'A'
        elif score >= 80:
            letter = 'B'
        elif score >= 70:
            letter = 'C'
        elif score >= 60:
            letter = 'D'
        else:
            letter = 'F'
        
        return {'score': score, 'letter': letter}
    
    def _identify_strengths(self, metrics: Dict) -> List[str]:
        """Identify strengths based on metrics"""
        strengths = []
        
        resolution_rate = metrics.get('resolution_rate', 0)
        response_time = metrics.get('average_response_time', float('inf'))
        resource_efficiency = metrics.get('resource_efficiency', 0)
        priority_satisfaction = metrics.get('priority_satisfaction', 0)
        
        if resolution_rate >= 0.8:
            strengths.append(f"Excellent incident resolution rate ({resolution_rate:.1%})")
        
        if response_time < 15:
            strengths.append(f"Very fast response times (avg: {response_time:.1f} min)")
        
        if resource_efficiency >= 0.7:
            strengths.append(f"High resource utilization ({resource_efficiency:.1%})")
        
        if priority_satisfaction >= 4.0:
            strengths.append("Excellent prioritization of critical incidents")
        
        return strengths
    
    def _identify_weaknesses(self, metrics: Dict) -> List[str]:
        """Identify weaknesses based on metrics"""
        weaknesses = []
        
        resolution_rate = metrics.get('resolution_rate', 0)
        response_time = metrics.get('average_response_time', 0)
        resource_efficiency = metrics.get('resource_efficiency', 0)
        priority_satisfaction = metrics.get('priority_satisfaction', 0)
        
        if resolution_rate < 0.6:
            weaknesses.append(f"Low incident resolution rate ({resolution_rate:.1%})")
        
        if response_time > 30:
            weaknesses.append(f"High response times (avg: {response_time:.1f} min)")
        
        if resource_efficiency < 0.4:
            weaknesses.append(f"Underutilized resources ({resource_efficiency:.1%})")
        
        if priority_satisfaction < 2.0:
            weaknesses.append("Poor prioritization of critical incidents")
        
        return weaknesses
    
    def _generate_recommendations(self, metrics: Dict) -> List[str]:
        """Generate recommendations based on metrics"""
        recommendations = []
        
        resolution_rate = metrics.get('resolution_rate', 0)
        response_time = metrics.get('average_response_time', 0)
        resource_efficiency = metrics.get('resource_efficiency', 0)
        
        if resolution_rate < 0.7:
            recommendations.append("Consider adding more resources or improving allocation algorithms")
        
        if response_time > 25:
            recommendations.append("Optimize resource positioning for faster response times")
        
        if resource_efficiency < 0.5:
            recommendations.append("Improve resource utilization through better allocation strategies")
        
        if metrics.get('priority_satisfaction', 0) < 3.0:
            recommendations.append("Enhance priority-based allocation to handle critical incidents first")
        
        return recommendations
    
    def _analyze_resource_efficiency(self, resource_utilization: Dict) -> Dict[str, Any]:
        """Analyze resource efficiency"""
        if not resource_utilization:
            return {'total_resources': 0, 'utilized_resources': 0, 'efficiency_by_type': {}}
        
        utilized_count = sum(1 for util in resource_utilization.values() if util['total_assignments'] > 0)
        total_count = len(resource_utilization)
        
        # Efficiency by resource type
        type_efficiency = {}
        for resource_id, util in resource_utilization.items():
            resource_type = util['resource_type']
            if resource_type not in type_efficiency:
                type_efficiency[resource_type] = {'total': 0, 'utilized': 0}
            
            type_efficiency[resource_type]['total'] += 1
            if util['total_assignments'] > 0:
                type_efficiency[resource_type]['utilized'] += 1
        
        # Calculate efficiency rates
        for resource_type in type_efficiency:
            total = type_efficiency[resource_type]['total']
            utilized = type_efficiency[resource_type]['utilized']
            type_efficiency[resource_type]['efficiency_rate'] = utilized / total if total > 0 else 0
        
        return {
            'total_resources': total_count,
            'utilized_resources': utilized_count,
            'overall_efficiency_rate': utilized_count / total_count if total_count > 0 else 0,
            'efficiency_by_type': type_efficiency
        }
    
    def _analyze_timeline(self, simulation_log: List[Dict]) -> Dict[str, Any]:
        """Analyze simulation timeline"""
        if not simulation_log:
            return {}
        
        events_by_type = {}
        time_points = []
        
        for event in simulation_log:
            event_type = event.get('event', 'unknown')
            time_point = event.get('time', 0)
            
            if event_type not in events_by_type:
                events_by_type[event_type] = 0
            events_by_type[event_type] += 1
            time_points.append(time_point)
        
        return {
            'total_events': len(simulation_log),
            'events_by_type': events_by_type,
            'timeline_span': max(time_points) - min(time_points) if time_points else 0,
            'event_frequency': len(simulation_log) / (max(time_points) + 1) if time_points else 0
        }
    
    def _calculate_weighted_scores(self, method_metrics: Dict[str, Dict]) -> Dict[str, float]:
        """Calculate weighted scores for method comparison"""
        scores = {}
        
        weights = {
            'resolution_rate': 0.3,
            'average_response_time': -0.25,  # Negative because lower is better
            'resource_efficiency': 0.2,
            'priority_satisfaction': 0.15,
            'incidents_resolved': 0.1
        }
        
        for method_name, metrics in method_metrics.items():
            score = 0.0
            
            for metric, weight in weights.items():
                if metric in metrics:
                    value = metrics[metric]
                    if metric == 'average_response_time':
                        # Normalize response time (lower is better)
                        normalized_value = max(0, 1 - (value / 60.0))
                        score += abs(weight) * normalized_value
                    else:
                        # Normalize other metrics
                        if metric == 'resolution_rate':
                            normalized_value = value
                        elif metric == 'priority_satisfaction':
                            normalized_value = value / 5.0
                        else:
                            normalized_value = min(1.0, value)
                        
                        score += weight * normalized_value
            
            scores[method_name] = max(0.0, score)
        
        return scores
    
    def _generate_comparison_insights(self, method_results: Dict, comparison: Dict) -> List[str]:
        """Generate insights from method comparison"""
        insights = []
        
        if 'overall_ranking' in comparison and comparison['overall_ranking']:
            best_method = comparison['overall_ranking'][0][0]
            insights.append(f"Overall best performing method: {best_method}")
        
        if 'winner_by_metric' in comparison:
            winners = comparison['winner_by_metric']
            
            # Check if one method dominates
            winner_counts = {}
            for metric, winner in winners.items():
                winner_counts[winner] = winner_counts.get(winner, 0) + 1
            
            if winner_counts:
                dominant_method = max(winner_counts, key=winner_counts.get)
                wins = winner_counts[dominant_method]
                total_metrics = len(winners)
                
                if wins >= total_metrics * 0.6:  # Wins 60% or more of metrics
                    insights.append(f"{dominant_method} dominates in {wins}/{total_metrics} key metrics")
        
        return insights
    
    def _flatten_dict(self, d: Dict, parent_key: str = '', sep: str = '_') -> Dict:
        """Flatten nested dictionary for CSV export"""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)


# Utility functions for quick evaluations

def quick_evaluation(allocations: List[Dict], resources_df: pd.DataFrame, 
                    incidents_df: pd.DataFrame) -> Dict[str, float]:
    """
    Quick evaluation function for basic metrics
    
    Args:
        allocations: List of allocations
        resources_df: Resources DataFrame
        incidents_df: Incidents DataFrame
        
    Returns:
        Basic metrics dictionary
    """
    evaluator = PerformanceEvaluator()
    return evaluator.evaluate_allocation_quality(allocations, resources_df, incidents_df)


def compare_allocation_methods(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Quick comparison of allocation methods
    
    Args:
        results: Dictionary of method_name -> results
        
    Returns:
        Comparison analysis
    """
    evaluator = PerformanceEvaluator()
    return evaluator.compare_methods(results)


if __name__ == "__main__":
    # Test the performance evaluator
    print("Testing PerformanceEvaluator...")
    
    evaluator = PerformanceEvaluator()
    
    # Create sample data
    sample_allocations = [
        {
            'resource_id': 'R001',
            'incident_id': 'I001',
            'estimated_response_time': 15.5,
            'confidence': 0.9
        },
        {
            'resource_id': 'R002',
            'incident_id': 'I002',
            'estimated_response_time': 8.2,
            'confidence': 0.85
        }
    ]
    
    sample_resources = pd.DataFrame([
        {'resource_id': 'R001', 'resource_type': 'police', 'is_available': True},
        {'resource_id': 'R002', 'resource_type': 'ambulance', 'is_available': True}
    ])
    
    sample_incidents = pd.DataFrame([
        {'incident_id': 'I001', 'priority': 1, 'severity_score': 3, 'affected_people': 10, 'parsed_resources_needed': {'police': 1}},
        {'incident_id': 'I002', 'priority': 2, 'severity_score': 4, 'affected_people': 5, 'parsed_resources_needed': {'ambulance': 1}}
    ])
    
    # Test evaluation
    metrics = evaluator.evaluate_allocation_quality(sample_allocations, sample_resources, sample_incidents)
    print("Sample evaluation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\nPerformanceEvaluator test completed!")
