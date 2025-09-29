# AI-based Resource Allocation for Emergency Security Planning

🚨 **An intelligent system for optimally allocating limited security resources during emergency scenarios**

## Overview

This project implements an AI-driven system that optimally allocates limited security resources (police units, ambulances, drones) during emergency scenarios such as terror threats, riots, disasters, and mass gatherings. The system uses multiple optimization approaches and provides real-time decision support through an interactive dashboard.

### Key Features

- 🎯 **Multiple Allocation Algorithms**: Linear Programming, Reinforcement Learning, and Graph-based optimization
- 🎮 **Emergency Simulation Engine**: Test allocation strategies in synthetic emergency scenarios  
- 📊 **Interactive Dashboard**: Real-time visualization and decision support interface
- 📈 **Performance Evaluation**: Comprehensive metrics and comparison tools
- 🗺️ **Geographic Modeling**: City layout modeling using graph networks
- ⚡ **Real-time Optimization**: Fast response to changing emergency situations

## Project Structure

```
AI-based Resource Allocation for Emergency Security Planning/
├── data/                           # Sample datasets and data loaders
│   ├── resources.csv              # Resource configuration data
│   ├── incidents.csv              # Emergency incidents data  
│   ├── map_nodes.csv              # City map and routing data
│   └── data_loader.py             # Data loading utilities
├── models/                         # ML and optimization algorithms
│   ├── rl_allocator.py            # Reinforcement Learning model
│   ├── graph_optimizer.py         # Graph-based optimization
│   └── linear_optimizer.py        # Linear Programming baseline
├── simulation/                     # Emergency scenario simulation
│   └── emergency_simulator.py     # Simulation engine
├── dashboard/                      # Streamlit web interface
│   └── app.py                     # Main dashboard application
├── utils/                         # Helper functions and evaluation
│   └── evaluation.py             # Performance evaluation tools
├── run.py                         # Main application runner
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Quick Setup

1. **Clone or download the project:**
   ```bash
   git clone https://github.com/sudha-1290/AI-based-Resource-Allocation-for-Emergency-Security-Planning
   cd "AI-based Resource Allocation for Emergency Security Planning"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation:**
   ```bash
   python run.py --check-deps
   ```

### Alternative Installation (Virtual Environment)

```bash
# Create virtual environment
python -m venv emergency-allocation-env

# Activate virtual environment
# On Windows:
emergency-allocation-env\Scripts\activate
# On macOS/Linux:
source emergency-allocation-env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Launch Interactive Dashboard
```bash
python run.py --dashboard
```
This starts the web interface at `http://localhost:8501`

### 2. Run Example Allocation
```bash
python run.py --example
```
Demonstrates basic resource allocation optimization

### 3. Run Simulation Demo
```bash
python run.py --simulate
```
Shows emergency scenario simulation

### 4. Run System Tests
```bash
python run.py --test
```
Verifies all components are working correctly

## Usage Guide

### Dashboard Features

The interactive dashboard provides several key interfaces:

#### 📊 Overview
- System status and key metrics
- Resource and incident summaries
- Real-time performance indicators

#### 🗺️ Resource Map
- Interactive map showing resource and incident locations
- Real-time allocation visualization
- Geographic coverage analysis

#### 🎯 Allocation Optimizer
- Run different optimization algorithms
- Configure objectives and constraints
- Export optimization results

#### 🎮 Simulation Center
- Create custom emergency scenarios
- Compare allocation strategies
- Analyze performance over time

#### 📈 Performance Analysis
- Detailed performance metrics
- Method comparison tools
- Historical trend analysis

### Algorithm Options

#### 1. Linear Programming (LP)
- **Best for**: Optimal solutions with clear objectives
- **Advantages**: Guaranteed optimal solutions, fast execution
- **Use cases**: Single-objective optimization, baseline comparisons

#### 2. Multi-Objective Optimization
- **Best for**: Balancing multiple competing objectives
- **Advantages**: Customizable objective weights
- **Use cases**: Complex scenarios requiring trade-offs

#### 3. Graph-based Optimization
- **Best for**: Geographic routing and coverage optimization  
- **Advantages**: Considers real-world constraints like travel routes
- **Use cases**: Urban scenarios with complex geography

#### 4. Reinforcement Learning (RL)
- **Best for**: Dynamic, evolving scenarios
- **Advantages**: Learns from experience, adapts to patterns
- **Use cases**: Long-term optimization, recurring scenarios

### Emergency Scenarios

The system supports various emergency types:

- **🔥 Riots**: Escalating civil unrest requiring crowd control
- **💥 Terror Attacks**: High-priority threats requiring rapid response
- **🌪️ Natural Disasters**: Large-scale incidents with cascading effects
- **👥 Mass Gatherings**: Preventive resource positioning
- **🚨 Multi-Incident**: Simultaneous emergency situations

## Data Format

### Resources Data (resources.csv)
```csv
resource_id,resource_type,current_x,current_y,capacity,speed_kmh,availability,specialization
R001,police,10.5,20.3,4,60,available,riot_control
R006,ambulance,11.3,19.8,2,80,available,emergency
R011,drone,10.0,20.0,0,120,available,surveillance
```

### Incidents Data (incidents.csv) 
```csv
incident_id,incident_type,location_x,location_y,severity,affected_people,priority,resources_needed
I001,riot,12.0,21.0,high,150,1,police:3|ambulance:2
I002,medical_emergency,16.5,19.2,medium,1,2,ambulance:1
I003,terror_threat,14.8,23.1,critical,500,1,police:5|ambulance:3|drone:2
```

### Map Nodes Data (map_nodes.csv)
```csv
node_id,x_coord,y_coord,node_type,risk_level,population_density,accessibility,connected_nodes
N001,8.0,15.0,intersection,0.2,low,high,"N002,N005,N010"
N002,10.0,15.0,intersection,0.3,medium,high,"N001,N003,N011"
```

## API Reference

### DataLoader Class
```python
from data.data_loader import DataLoader

loader = DataLoader('data')
resources_df = loader.load_resources()
incidents_df = loader.load_incidents()
map_nodes_df = loader.load_map_nodes()
```

### Linear Programming Allocator
```python
from models.linear_optimizer import LinearProgrammingAllocator

allocator = LinearProgrammingAllocator()
allocations = allocator.optimize_allocation(resources_df, incidents_df)
```

### Simulation Engine
```python
from simulation.emergency_simulator import SimulationEngine

sim_engine = SimulationEngine()
scenario = sim_engine.create_scenario('riot', 'medium')
results = sim_engine.run_simulation(scenario, resources_df, allocator)
```

### Performance Evaluation
```python
from utils.evaluation import PerformanceEvaluator

evaluator = PerformanceEvaluator()
metrics = evaluator.evaluate_allocation_quality(allocations, resources_df, incidents_df)
```

## Performance Metrics

The system tracks multiple performance indicators:

### Core Metrics
- **Resolution Rate**: Percentage of incidents successfully resolved
- **Average Response Time**: Mean time to reach incident locations  
- **Resource Utilization**: Percentage of available resources deployed
- **Priority Satisfaction**: How well high-priority incidents are handled

### Advanced Metrics
- **Coverage Score**: Geographic area effectively covered
- **Type Matching Rate**: Percentage of appropriate resource-incident matches
- **Efficiency Score**: Composite performance indicator
- **Confidence Level**: Algorithm certainty in recommendations

## Configuration

### Algorithm Parameters

Configure optimization parameters in the dashboard or programmatically:

```python
# Multi-objective weights
weights = {
    'response_time': 0.4,
    'priority': 0.3, 
    'coverage': 0.2,
    'resource_efficiency': 0.1
}

# Run optimization
allocations = multi_optimizer.optimize_multi_objective(
    resources_df, incidents_df, weights
)
```

### Simulation Parameters

Customize simulation scenarios:

```python
# Create custom scenario
scenario = sim_engine.create_scenario(
    scenario_type='riot',
    complexity='high'  # 'low', 'medium', 'high'
)

# Set duration
scenario.duration_minutes = 120
```

## Troubleshooting

### Common Issues

#### Import Errors
```bash
# Check dependencies
python run.py --check-deps

# Reinstall requirements  
pip install -r requirements.txt --upgrade
```

#### Dashboard Not Loading
```bash
# Try different port
streamlit run dashboard/app.py --server.port=8502

# Check firewall/proxy settings
```

#### Optimization Solver Errors
```bash
# Install OR-Tools properly
pip uninstall ortools
pip install ortools>=9.5.0

# Fallback to greedy allocation if solvers fail
```

#### Memory Issues
- Reduce dataset size for testing
- Use smaller simulation scenarios
- Close other applications

### Getting Help

1. **Check logs**: Error messages provide detailed information
2. **Run tests**: `python run.py --test` to verify system components  
3. **Verify data**: Ensure CSV files are properly formatted
4. **Check dependencies**: Run `python run.py --check-deps`

## Contributing

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest black flake8

# Run code formatting
black .

# Run linting  
flake8 .

# Run tests
pytest
```

### Adding New Features

1. **New Algorithms**: Add to `/models` directory
2. **New Scenarios**: Extend `/simulation/emergency_simulator.py`
3. **Dashboard Pages**: Add to `/dashboard/app.py`
4. **Evaluation Metrics**: Extend `/utils/evaluation.py`

## System Requirements

### Minimum Requirements
- Python 3.8+
- 4GB RAM
- 2GB disk space
- Modern web browser

### Recommended Requirements  
- Python 3.9+
- 8GB RAM
- SSD storage
- Multi-core CPU
- Chrome/Firefox browser

## License

This project is provided for educational and research purposes. Please ensure compliance with relevant regulations when adapting for real emergency management systems.

## Acknowledgments

- OR-Tools for optimization capabilities
- NetworkX for graph processing
- Streamlit for dashboard framework
- PyTorch for machine learning components
- Plotly for interactive visualizations

---

## Quick Command Reference

```bash
# Essential commands
python run.py --dashboard    # Start web interface
python run.py --example     # Run basic example
python run.py --simulate    # Run simulation demo
python run.py --test        # System verification
python run.py --info        # Show system info
python run.py --help        # Show all options

# Development commands  
pip install -r requirements.txt  # Install dependencies
python run.py --check-deps       # Verify installation
```

🚨 **Ready to optimize emergency response? Run `python run.py --dashboard` to get started!**
