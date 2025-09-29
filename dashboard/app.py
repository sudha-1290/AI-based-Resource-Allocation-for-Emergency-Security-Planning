"""
Streamlit Dashboard for Emergency Resource Allocation System
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from typing import Dict, List, Any
import json
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data.data_loader import DataLoader
from models.linear_optimizer import LinearProgrammingAllocator, MultiObjectiveOptimizer
from models.graph_optimizer import create_graph_optimizer
from simulation.emergency_simulator import SimulationEngine
from utils.evaluation import PerformanceEvaluator


class EmergencyDashboard:
    """
    Main dashboard class for emergency resource allocation system
    """
    
    def __init__(self):
        """Initialize dashboard"""
        self.data_loader = DataLoader('data')
        self.load_data()
        
        # Initialize allocators
        self.lp_allocator = LinearProgrammingAllocator()
        self.multi_optimizer = MultiObjectiveOptimizer()
        self.graph_optimizer = None
        self.sim_engine = SimulationEngine()
        
        # State management
        if 'allocation_results' not in st.session_state:
            st.session_state.allocation_results = None
        if 'simulation_results' not in st.session_state:
            st.session_state.simulation_results = None
    
    def load_data(self):
        """Load all data"""
        try:
            self.resources_df = self.data_loader.load_resources()
            self.incidents_df = self.data_loader.load_incidents()
            self.map_nodes_df = self.data_loader.load_map_nodes()
            
            # Initialize graph optimizer with map data
            if len(self.map_nodes_df) > 0:
                self.graph_optimizer = create_graph_optimizer(self.map_nodes_df)
            
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            st.stop()
    
    def main(self):
        """Main dashboard interface"""
        st.set_page_config(
            page_title="Emergency Resource Allocation System",
            page_icon="🚨",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        st.title("🚨 AI-Based Emergency Resource Allocation System")
        st.markdown("---")
        
        # Sidebar navigation
        page = st.sidebar.selectbox(
            "Navigate to:",
            [
                "📊 Overview",
                "🗺️ Resource Map", 
                "🎯 Allocation Optimizer",
                "🎮 Simulation Center",
                "📈 Performance Analysis",
                "⚙️ System Configuration"
            ]
        )
        
        if page == "📊 Overview":
            self.show_overview()
        elif page == "🗺️ Resource Map":
            self.show_resource_map()
        elif page == "🎯 Allocation Optimizer":
            self.show_allocation_optimizer()
        elif page == "🎮 Simulation Center":
            self.show_simulation_center()
        elif page == "📈 Performance Analysis":
            self.show_performance_analysis()
        elif page == "⚙️ System Configuration":
            self.show_system_config()
    
    def show_overview(self):
        """Show system overview"""
        st.header("System Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Resources",
                value=len(self.resources_df),
                delta=f"{len(self.resources_df[self.resources_df['is_available']])} available"
            )
        
        with col2:
            st.metric(
                label="Active Incidents",
                value=len(self.incidents_df),
                delta=f"{len(self.incidents_df[self.incidents_df['priority'] <= 2])} high priority"
            )
        
        with col3:
            avg_response_estimate = self._calculate_avg_response_estimate()
            st.metric(
                label="Avg Response Time",
                value=f"{avg_response_estimate:.1f} min",
                delta="Estimated"
            )
        
        with col4:
            coverage_estimate = self._calculate_coverage_estimate()
            st.metric(
                label="Coverage Score",
                value=f"{coverage_estimate:.2f}",
                delta="Current setup"
            )
        
        # Data summaries
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Resource Distribution")
            resource_dist = self.resources_df['resource_type'].value_counts()
            fig_resources = px.pie(
                values=resource_dist.values,
                names=resource_dist.index,
                title="Resources by Type"
            )
            st.plotly_chart(fig_resources, use_container_width=True)
        
        with col2:
            st.subheader("Incident Severity")
            incident_severity = self.incidents_df['severity'].value_counts()
            fig_incidents = px.bar(
                x=incident_severity.index,
                y=incident_severity.values,
                title="Incidents by Severity",
                color=incident_severity.values,
                color_continuous_scale="Reds"
            )
            st.plotly_chart(fig_incidents, use_container_width=True)
        
        # Resource status table
        st.subheader("Resource Status")
        resource_summary = self._create_resource_summary_table()
        st.dataframe(resource_summary, use_container_width=True)
        
        # Recent incidents
        st.subheader("Recent Incidents")
        incidents_display = self.incidents_df[['incident_id', 'incident_type', 'severity', 'priority', 'affected_people']].head(10)
        st.dataframe(incidents_display, use_container_width=True)
    
    def show_resource_map(self):
        """Show interactive resource map"""
        st.header("Resource and Incident Map")
        
        # Map controls
        col1, col2, col3 = st.columns(3)
        with col1:
            show_resources = st.checkbox("Show Resources", value=True)
        with col2:
            show_incidents = st.checkbox("Show Incidents", value=True)
        with col3:
            show_allocations = st.checkbox("Show Allocations", value=False)
        
        # Create map
        fig = go.Figure()
        
        # Add resources
        if show_resources:
            for resource_type in self.resources_df['resource_type'].unique():
                type_resources = self.resources_df[self.resources_df['resource_type'] == resource_type]
                available_resources = type_resources[type_resources['is_available']]
                busy_resources = type_resources[~type_resources['is_available']]
                
                # Available resources
                if len(available_resources) > 0:
                    fig.add_trace(go.Scatter(
                        x=available_resources['current_x'],
                        y=available_resources['current_y'],
                        mode='markers',
                        name=f'{resource_type.title()} (Available)',
                        marker=dict(
                            size=12,
                            symbol='circle',
                            color=self._get_resource_color(resource_type),
                            line=dict(width=2, color='white')
                        ),
                        text=available_resources['resource_id'],
                        hovertemplate=f"<b>%{{text}}</b><br>{resource_type.title()}<br>Status: Available<extra></extra>"
                    ))
                
                # Busy resources
                if len(busy_resources) > 0:
                    fig.add_trace(go.Scatter(
                        x=busy_resources['current_x'],
                        y=busy_resources['current_y'],
                        mode='markers',
                        name=f'{resource_type.title()} (Busy)',
                        marker=dict(
                            size=12,
                            symbol='circle',
                            color=self._get_resource_color(resource_type),
                            opacity=0.5,
                            line=dict(width=2, color='red')
                        ),
                        text=busy_resources['resource_id'],
                        hovertemplate=f"<b>%{{text}}</b><br>{resource_type.title()}<br>Status: Busy<extra></extra>"
                    ))
        
        # Add incidents
        if show_incidents:
            severity_colors = {'low': 'green', 'medium': 'yellow', 'high': 'orange', 'critical': 'red'}
            for severity in self.incidents_df['severity'].unique():
                severity_incidents = self.incidents_df[self.incidents_df['severity'] == severity]
                
                fig.add_trace(go.Scatter(
                    x=severity_incidents['location_x'],
                    y=severity_incidents['location_y'],
                    mode='markers',
                    name=f'Incidents ({severity.title()})',
                    marker=dict(
                        size=15,
                        symbol='diamond',
                        color=severity_colors.get(severity, 'blue'),
                        line=dict(width=2, color='black')
                    ),
                    text=severity_incidents['incident_id'],
                    customdata=severity_incidents['incident_type'],
                    hovertemplate="<b>%{text}</b><br>Type: %{customdata}<br>Severity: " + severity + "<extra></extra>"
                ))
        
        # Add allocations if available
        if show_allocations and st.session_state.allocation_results:
            self._add_allocation_lines_to_map(fig)
        
        fig.update_layout(
            title="Resource and Incident Distribution",
            xaxis_title="X Coordinate",
            yaxis_title="Y Coordinate",
            height=600,
            showlegend=True
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Map statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Map Coverage Area", f"{self._calculate_map_area():.1f} sq units")
        with col2:
            st.metric("Resource Density", f"{len(self.resources_df) / self._calculate_map_area():.2f} per sq unit")
        with col3:
            st.metric("Incident Density", f"{len(self.incidents_df) / self._calculate_map_area():.2f} per sq unit")
    
    def show_allocation_optimizer(self):
        """Show allocation optimization interface"""
        st.header("Resource Allocation Optimizer")
        
        # Optimizer selection
        col1, col2 = st.columns(2)
        with col1:
            optimization_method = st.selectbox(
                "Select Optimization Method:",
                ["Linear Programming", "Multi-Objective Optimization", "Graph-based Optimization"]
            )
        
        with col2:
            if optimization_method == "Multi-Objective Optimization":
                st.subheader("Objective Weights")
                weight_response_time = st.slider("Response Time", 0.0, 1.0, 0.4, 0.1)
                weight_priority = st.slider("Priority", 0.0, 1.0, 0.3, 0.1)
                weight_coverage = st.slider("Coverage", 0.0, 1.0, 0.2, 0.1)
                weight_efficiency = st.slider("Resource Efficiency", 0.0, 1.0, 0.1, 0.1)
                
                # Normalize weights
                total_weight = weight_response_time + weight_priority + weight_coverage + weight_efficiency
                if total_weight > 0:
                    weights = {
                        'response_time': weight_response_time / total_weight,
                        'priority': weight_priority / total_weight,
                        'coverage': weight_coverage / total_weight,
                        'resource_efficiency': weight_efficiency / total_weight
                    }
                else:
                    weights = {'response_time': 0.4, 'priority': 0.3, 'coverage': 0.2, 'resource_efficiency': 0.1}
            else:
                weights = None
        
        # Filter options
        st.subheader("Filter Options")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            resource_types = st.multiselect(
                "Resource Types",
                options=self.resources_df['resource_type'].unique().tolist(),
                default=self.resources_df['resource_type'].unique().tolist()
            )
        
        with col2:
            max_priority = st.selectbox(
                "Max Priority Level",
                options=[1, 2, 3],
                index=1,
                help="1=Highest priority, 3=Lowest priority"
            )
        
        with col3:
            min_severity_score = st.selectbox(
                "Min Severity Score",
                options=[1, 2, 3, 4],
                index=1,
                help="1=Low, 4=Critical"
            )
        
        # Run optimization
        if st.button("🎯 Run Optimization", type="primary"):
            with st.spinner("Running optimization..."):
                # Filter data
                filtered_resources = self.resources_df[
                    (self.resources_df['resource_type'].isin(resource_types)) &
                    (self.resources_df['is_available'])
                ].copy()
                
                filtered_incidents = self.incidents_df[
                    (self.incidents_df['priority'] <= max_priority) &
                    (self.incidents_df['severity_score'] >= min_severity_score)
                ].copy()
                
                # Run optimization
                try:
                    if optimization_method == "Linear Programming":
                        allocations = self.lp_allocator.optimize_allocation(
                            filtered_resources, filtered_incidents, 'minimize_response_time'
                        )
                    elif optimization_method == "Multi-Objective Optimization":
                        allocations = self.multi_optimizer.optimize_multi_objective(
                            filtered_resources, filtered_incidents, weights
                        )
                    elif optimization_method == "Graph-based Optimization" and self.graph_optimizer:
                        allocations = self.graph_optimizer.optimize_resource_allocation(
                            filtered_resources, filtered_incidents, 'minimize_response_time'
                        )
                    else:
                        st.error("Graph optimizer not available (map data required)")
                        allocations = []
                    
                    st.session_state.allocation_results = {
                        'allocations': allocations,
                        'method': optimization_method,
                        'resources': filtered_resources,
                        'incidents': filtered_incidents,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    st.success(f"Optimization complete! Found {len(allocations)} allocations.")
                    
                except Exception as e:
                    st.error(f"Optimization failed: {str(e)}")
        
        # Display results
        if st.session_state.allocation_results:
            st.subheader("Optimization Results")
            
            allocations = st.session_state.allocation_results['allocations']
            
            if allocations:
                # Summary metrics
                col1, col2, col3, col4 = st.columns(4)
                
                response_times = [a['estimated_response_time'] for a in allocations]
                
                with col1:
                    st.metric("Total Allocations", len(allocations))
                with col2:
                    st.metric("Avg Response Time", f"{np.mean(response_times):.2f} min")
                with col3:
                    st.metric("Max Response Time", f"{max(response_times):.2f} min")
                with col4:
                    confidence_scores = [a.get('confidence', 0.8) for a in allocations]
                    st.metric("Avg Confidence", f"{np.mean(confidence_scores):.2%}")
                
                # Allocation table
                allocation_df = pd.DataFrame(allocations)
                st.dataframe(allocation_df, use_container_width=True)
                
                # Response time distribution
                fig_hist = px.histogram(
                    x=response_times,
                    title="Response Time Distribution",
                    labels={'x': 'Response Time (minutes)', 'y': 'Count'},
                    nbins=20
                )
                st.plotly_chart(fig_hist, use_container_width=True)
                
                # Export results
                if st.button("📥 Export Results"):
                    results_json = json.dumps(st.session_state.allocation_results, indent=2, default=str)
                    st.download_button(
                        label="Download JSON",
                        data=results_json,
                        file_name=f"allocation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
            else:
                st.info("No allocations found with current filters.")
    
    def show_simulation_center(self):
        """Show simulation interface"""
        st.header("Emergency Simulation Center")
        
        # Simulation configuration
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Scenario Configuration")
            scenario_type = st.selectbox(
                "Scenario Type",
                ["riot", "terror_attack", "natural_disaster", "mass_gathering", "multi_incident"]
            )
            
            complexity = st.selectbox(
                "Complexity Level",
                ["low", "medium", "high"]
            )
            
            duration = st.number_input(
                "Duration (minutes)",
                min_value=30,
                max_value=300,
                value=90,
                step=15
            )
        
        with col2:
            st.subheader("Allocation Methods to Compare")
            compare_lp = st.checkbox("Linear Programming", value=True)
            compare_graph = st.checkbox("Graph-based", value=bool(self.graph_optimizer))
            compare_greedy = st.checkbox("Greedy Baseline", value=True)
        
        # Run simulation
        if st.button("🎮 Run Simulation", type="primary"):
            with st.spinner("Running simulation scenarios..."):
                try:
                    # Create scenario
                    scenario = self.sim_engine.create_scenario(scenario_type, complexity)
                    scenario.duration_minutes = duration
                    
                    # Prepare allocators
                    allocators = {}
                    if compare_lp:
                        allocators['Linear Programming'] = self.lp_allocator
                    if compare_graph and self.graph_optimizer:
                        allocators['Graph-based'] = self.graph_optimizer
                    if compare_greedy:
                        allocators['Greedy'] = None  # Will use built-in greedy
                    
                    # Run comparison
                    results = self.sim_engine.compare_allocation_methods(
                        scenario, self.resources_df, allocators
                    )
                    
                    st.session_state.simulation_results = {
                        'results': results,
                        'scenario_info': {
                            'type': scenario_type,
                            'complexity': complexity,
                            'duration': duration,
                            'id': scenario.scenario_id
                        },
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    st.success("Simulation completed!")
                    
                except Exception as e:
                    st.error(f"Simulation failed: {str(e)}")
        
        # Display simulation results
        if st.session_state.simulation_results:
            st.subheader("Simulation Results")
            
            results = st.session_state.simulation_results['results']
            scenario_info = st.session_state.simulation_results['scenario_info']
            
            st.info(f"Scenario: {scenario_info['type']} ({scenario_info['complexity']}) - {scenario_info['duration']} minutes")
            
            # Comparison metrics
            metrics_df = self._create_simulation_comparison_table(results)
            st.dataframe(metrics_df, use_container_width=True)
            
            # Visualization
            col1, col2 = st.columns(2)
            
            with col1:
                # Resolution rate comparison
                methods = list(results.keys())
                resolution_rates = [results[method]['metrics']['resolution_rate'] for method in methods]
                
                fig_resolution = px.bar(
                    x=methods,
                    y=resolution_rates,
                    title="Incident Resolution Rate by Method",
                    labels={'y': 'Resolution Rate', 'x': 'Method'},
                    color=resolution_rates,
                    color_continuous_scale="Viridis"
                )
                st.plotly_chart(fig_resolution, use_container_width=True)
            
            with col2:
                # Response time comparison
                avg_response_times = [results[method]['metrics']['average_response_time'] for method in methods]
                
                fig_response = px.bar(
                    x=methods,
                    y=avg_response_times,
                    title="Average Response Time by Method",
                    labels={'y': 'Response Time (min)', 'x': 'Method'},
                    color=avg_response_times,
                    color_continuous_scale="Reds_r"
                )
                st.plotly_chart(fig_response, use_container_width=True)
            
            # Detailed results for each method
            selected_method = st.selectbox("View Detailed Results for:", methods)
            
            if selected_method:
                method_result = results[selected_method]
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Incidents Resolved", method_result['metrics']['incidents_resolved'])
                    st.metric("Resolution Rate", f"{method_result['metrics']['resolution_rate']:.2%}")
                
                with col2:
                    st.metric("Average Response Time", f"{method_result['metrics']['average_response_time']:.2f} min")
                    st.metric("Total Response Time", f"{method_result['metrics']['total_response_time']:.2f} min")
                
                with col3:
                    st.metric("Resource Efficiency", f"{method_result['metrics']['resource_efficiency']:.2f}")
                    st.metric("Priority Satisfaction", f"{method_result['metrics']['priority_satisfaction']:.2f}")
                
                # Resource utilization
                st.subheader(f"Resource Utilization - {selected_method}")
                utilization_data = []
                for resource_id, util in method_result['resource_utilization'].items():
                    utilization_data.append({
                        'Resource ID': resource_id,
                        'Type': util['resource_type'],
                        'Assignments': util['total_assignments'],
                        'Travel Time': f"{util['total_travel_time']:.2f} min",
                        'Utilization Rate': f"{util['utilization_rate']:.2%}"
                    })
                
                if utilization_data:
                    util_df = pd.DataFrame(utilization_data)
                    st.dataframe(util_df, use_container_width=True)
    
    def show_performance_analysis(self):
        """Show performance analysis dashboard"""
        st.header("Performance Analysis")
        
        # Analysis options
        analysis_type = st.selectbox(
            "Analysis Type",
            ["Resource Utilization", "Response Time Analysis", "Coverage Analysis", "Historical Trends"]
        )
        
        if analysis_type == "Resource Utilization":
            self._show_resource_utilization_analysis()
        elif analysis_type == "Response Time Analysis":
            self._show_response_time_analysis()
        elif analysis_type == "Coverage Analysis":
            self._show_coverage_analysis()
        elif analysis_type == "Historical Trends":
            self._show_historical_trends()
    
    def show_system_config(self):
        """Show system configuration"""
        st.header("System Configuration")
        
        tab1, tab2, tab3 = st.tabs(["Data Configuration", "Algorithm Parameters", "System Status"])
        
        with tab1:
            st.subheader("Data Sources")
            
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"Resources: {len(self.resources_df)} records")
                if st.button("Reload Resources"):
                    self.resources_df = self.data_loader.load_resources()
                    st.success("Resources reloaded!")
            
            with col2:
                st.info(f"Incidents: {len(self.incidents_df)} records")
                if st.button("Reload Incidents"):
                    self.incidents_df = self.data_loader.load_incidents()
                    st.success("Incidents reloaded!")
            
            st.info(f"Map Nodes: {len(self.map_nodes_df)} records")
            if st.button("Reload Map Data"):
                self.map_nodes_df = self.data_loader.load_map_nodes()
                self.graph_optimizer = create_graph_optimizer(self.map_nodes_df) if len(self.map_nodes_df) > 0 else None
                st.success("Map data reloaded!")
        
        with tab2:
            st.subheader("Algorithm Parameters")
            
            # LP Parameters
            st.write("**Linear Programming**")
            solver_type = st.selectbox("Solver Type", ["SCIP", "CBC", "GLOP"], index=0)
            
            # Multi-objective weights
            st.write("**Multi-Objective Optimization**")
            st.slider("Default Response Time Weight", 0.0, 1.0, 0.4, 0.1, key="default_response_weight")
            st.slider("Default Priority Weight", 0.0, 1.0, 0.3, 0.1, key="default_priority_weight")
            
            # Graph parameters
            st.write("**Graph-based Optimization**")
            st.number_input("Coverage Radius", min_value=1.0, max_value=10.0, value=5.0, step=0.5, key="coverage_radius")
        
        with tab3:
            st.subheader("System Status")
            
            status_col1, status_col2 = st.columns(2)
            
            with status_col1:
                st.success("✅ Data Loader: Operational")
                st.success("✅ Linear Programming: Operational")
                st.success("✅ Multi-Objective Optimizer: Operational")
            
            with status_col2:
                graph_status = "✅ Graph Optimizer: Operational" if self.graph_optimizer else "❌ Graph Optimizer: Not Available"
                st.markdown(graph_status)
                st.success("✅ Simulation Engine: Operational")
                st.success("✅ Dashboard: Operational")
            
            # System info
            st.subheader("System Information")
            system_info = {
                "Python Version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                "Streamlit Version": st.__version__,
                "Working Directory": os.getcwd(),
                "Data Directory": os.path.join(os.getcwd(), 'data'),
                "Total System Memory": "N/A"
            }
            
            for key, value in system_info.items():
                st.text(f"{key}: {value}")
    
    # Helper methods
    def _calculate_avg_response_estimate(self) -> float:
        """Calculate average response time estimate"""
        if len(self.resources_df) == 0 or len(self.incidents_df) == 0:
            return 0.0
        
        # Simple estimation based on average distance
        resource_positions = self.resources_df[['current_x', 'current_y']].values
        incident_positions = self.incidents_df[['location_x', 'location_y']].values
        
        distances = []
        for incident_pos in incident_positions:
            min_dist = min([
                np.sqrt((incident_pos[0] - res_pos[0])**2 + (incident_pos[1] - res_pos[1])**2)
                for res_pos in resource_positions
            ])
            distances.append(min_dist)
        
        avg_distance = np.mean(distances) if distances else 0
        avg_speed = self.resources_df['speed_kmh'].mean()
        
        return (avg_distance / avg_speed) * 60 if avg_speed > 0 else 0.0
    
    def _calculate_coverage_estimate(self) -> float:
        """Calculate coverage estimate"""
        if self.graph_optimizer:
            resource_positions = [(row['current_x'], row['current_y']) 
                                for _, row in self.resources_df.iterrows()]
            return self.graph_optimizer.city_graph.calculate_coverage_score(resource_positions)
        else:
            # Simple coverage estimate
            return min(1.0, len(self.resources_df) / len(self.incidents_df)) if len(self.incidents_df) > 0 else 1.0
    
    def _create_resource_summary_table(self) -> pd.DataFrame:
        """Create resource summary table"""
        summary = []
        for resource_type in self.resources_df['resource_type'].unique():
            type_resources = self.resources_df[self.resources_df['resource_type'] == resource_type]
            
            summary.append({
                'Resource Type': resource_type.title(),
                'Total': len(type_resources),
                'Available': len(type_resources[type_resources['is_available']]),
                'Busy': len(type_resources[~type_resources['is_available']]),
                'Avg Speed': f"{type_resources['speed_kmh'].mean():.0f} km/h",
                'Total Capacity': type_resources['capacity'].sum()
            })
        
        return pd.DataFrame(summary)
    
    def _get_resource_color(self, resource_type: str) -> str:
        """Get color for resource type"""
        color_map = {
            'police': 'blue',
            'ambulance': 'red',
            'drone': 'green',
            'fire': 'orange'
        }
        return color_map.get(resource_type, 'gray')
    
    def _add_allocation_lines_to_map(self, fig):
        """Add allocation lines to map"""
        if not st.session_state.allocation_results:
            return
        
        allocations = st.session_state.allocation_results['allocations']
        resources_df = st.session_state.allocation_results['resources']
        incidents_df = st.session_state.allocation_results['incidents']
        
        for allocation in allocations:
            resource = resources_df[resources_df['resource_id'] == allocation['resource_id']]
            incident = incidents_df[incidents_df['incident_id'] == allocation['incident_id']]
            
            if len(resource) > 0 and len(incident) > 0:
                fig.add_trace(go.Scatter(
                    x=[resource.iloc[0]['current_x'], incident.iloc[0]['location_x']],
                    y=[resource.iloc[0]['current_y'], incident.iloc[0]['location_y']],
                    mode='lines',
                    line=dict(color='purple', width=2, dash='dash'),
                    name='Allocation',
                    showlegend=False,
                    hovertemplate=f"Allocation: {allocation['resource_id']} → {allocation['incident_id']}<extra></extra>"
                ))
    
    def _calculate_map_area(self) -> float:
        """Calculate map area"""
        x_coords = list(self.resources_df['current_x']) + list(self.incidents_df['location_x'])
        y_coords = list(self.resources_df['current_y']) + list(self.incidents_df['location_y'])
        
        if not x_coords or not y_coords:
            return 1.0
        
        x_range = max(x_coords) - min(x_coords)
        y_range = max(y_coords) - min(y_coords)
        
        return max(1.0, x_range * y_range)
    
    def _create_simulation_comparison_table(self, results: Dict) -> pd.DataFrame:
        """Create simulation comparison table"""
        comparison_data = []
        
        for method, result in results.items():
            metrics = result['metrics']
            comparison_data.append({
                'Method': method,
                'Incidents Resolved': metrics['incidents_resolved'],
                'Resolution Rate': f"{metrics['resolution_rate']:.2%}",
                'Avg Response Time': f"{metrics['average_response_time']:.2f} min",
                'Resource Efficiency': f"{metrics['resource_efficiency']:.2f}",
                'Priority Satisfaction': f"{metrics['priority_satisfaction']:.2f}"
            })
        
        return pd.DataFrame(comparison_data)
    
    def _show_resource_utilization_analysis(self):
        """Show resource utilization analysis"""
        st.subheader("Resource Utilization Analysis")
        
        # Resource type distribution
        resource_dist = self.resources_df['resource_type'].value_counts()
        fig = px.pie(values=resource_dist.values, names=resource_dist.index, title="Resource Distribution")
        st.plotly_chart(fig, use_container_width=True)
        
        # Availability analysis
        availability_data = []
        for resource_type in self.resources_df['resource_type'].unique():
            type_resources = self.resources_df[self.resources_df['resource_type'] == resource_type]
            availability_data.append({
                'Resource Type': resource_type.title(),
                'Available': len(type_resources[type_resources['is_available']]),
                'Busy': len(type_resources[~type_resources['is_available']])
            })
        
        avail_df = pd.DataFrame(availability_data)
        fig2 = px.bar(avail_df, x='Resource Type', y=['Available', 'Busy'], 
                     title="Resource Availability by Type", barmode='stack')
        st.plotly_chart(fig2, use_container_width=True)
    
    def _show_response_time_analysis(self):
        """Show response time analysis"""
        st.subheader("Response Time Analysis")
        
        if st.session_state.allocation_results:
            allocations = st.session_state.allocation_results['allocations']
            response_times = [a['estimated_response_time'] for a in allocations]
            
            # Response time histogram
            fig = px.histogram(x=response_times, title="Response Time Distribution", 
                             labels={'x': 'Response Time (minutes)', 'y': 'Count'})
            st.plotly_chart(fig, use_container_width=True)
            
            # Statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean", f"{np.mean(response_times):.2f} min")
            with col2:
                st.metric("Median", f"{np.median(response_times):.2f} min")
            with col3:
                st.metric("Std Dev", f"{np.std(response_times):.2f} min")
            with col4:
                st.metric("Max", f"{max(response_times):.2f} min")
        else:
            st.info("Run allocation optimization to see response time analysis.")
    
    def _show_coverage_analysis(self):
        """Show coverage analysis"""
        st.subheader("Coverage Analysis")
        
        if self.graph_optimizer:
            # Current coverage
            resource_positions = [(row['current_x'], row['current_y']) 
                                for _, row in self.resources_df.iterrows()]
            coverage_score = self.graph_optimizer.city_graph.calculate_coverage_score(resource_positions)
            
            st.metric("Current Coverage Score", f"{coverage_score:.2%}")
            
            # Coverage by resource type
            type_coverage = {}
            for resource_type in self.resources_df['resource_type'].unique():
                type_resources = self.resources_df[self.resources_df['resource_type'] == resource_type]
                type_positions = [(row['current_x'], row['current_y']) for _, row in type_resources.iterrows()]
                if type_positions:
                    type_coverage[resource_type] = self.graph_optimizer.city_graph.calculate_coverage_score(type_positions)
            
            if type_coverage:
                fig = px.bar(x=list(type_coverage.keys()), y=list(type_coverage.values()),
                           title="Coverage Score by Resource Type",
                           labels={'x': 'Resource Type', 'y': 'Coverage Score'})
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Graph-based analysis not available without map data.")
    
    def _show_historical_trends(self):
        """Show historical trends"""
        st.subheader("Historical Trends")
        st.info("Historical data analysis would be implemented here with time-series data.")
        
        # Placeholder for historical analysis
        st.write("Features to implement:")
        st.write("- Historical response time trends")
        st.write("- Resource utilization over time")
        st.write("- Incident frequency patterns")
        st.write("- Performance metric trends")


if __name__ == "__main__":
    # Run the dashboard
    dashboard = EmergencyDashboard()
    dashboard.main()
