#!/usr/bin/env python3
"""
Emergency Resource Allocation System - Main Runner
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


def check_requirements():
    """Check if required packages are installed"""
    try:
        import streamlit
        import pandas
        import numpy
        import plotly
        import networkx
        import torch
        import ortools
        import sklearn
        print("✅ All required packages are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Please run: pip install -r requirements.txt")
        return False


def run_dashboard():
    """Run the Streamlit dashboard"""
    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
    
    if not dashboard_path.exists():
        print(f"❌ Dashboard file not found: {dashboard_path}")
        return False
    
    print("🚀 Starting Emergency Resource Allocation Dashboard...")
    print("📊 Dashboard will open in your default web browser")
    print("🔗 URL: http://localhost:8501")
    print("\n⚠️  Press Ctrl+C to stop the dashboard")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(dashboard_path),
            "--server.port=8501",
            "--server.headless=false"
        ])
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error running dashboard: {e}")
        return False
    
    return True


def run_tests():
    """Run system tests"""
    print("🧪 Running system tests...")
    
    test_modules = [
        "data.data_loader",
        "models.linear_optimizer", 
        "models.graph_optimizer",
        "simulation.emergency_simulator",
        "utils.evaluation"
    ]
    
    success_count = 0
    total_count = len(test_modules)
    
    for module in test_modules:
        try:
            print(f"Testing {module}...", end=" ")
            subprocess.run([
                sys.executable, "-c", f"import {module}; print('✅ OK')"
            ], check=True, capture_output=True)
            success_count += 1
        except subprocess.CalledProcessError:
            print("❌ FAILED")
        except Exception as e:
            print(f"❌ ERROR: {e}")
    
    print(f"\n📊 Test Results: {success_count}/{total_count} modules passed")
    
    if success_count == total_count:
        print("✅ All tests passed!")
        return True
    else:
        print("❌ Some tests failed")
        return False


def run_example():
    """Run a simple example allocation"""
    print("🎯 Running example resource allocation...")
    
    try:
        # Import required modules
        from data.data_loader import DataLoader
        from models.linear_optimizer import LinearProgrammingAllocator
        from utils.evaluation import PerformanceEvaluator
        
        # Load data
        print("📂 Loading sample data...")
        loader = DataLoader()
        resources_df = loader.get_available_resources()
        incidents_df = loader.get_high_priority_incidents()
        
        print(f"📊 Loaded {len(resources_df)} resources and {len(incidents_df)} incidents")
        
        # Run allocation
        print("⚙️  Running linear programming optimization...")
        allocator = LinearProgrammingAllocator()
        allocations = allocator.optimize_allocation(resources_df, incidents_df)
        
        print(f"🎯 Generated {len(allocations)} resource allocations")
        
        # Evaluate results
        print("📈 Evaluating allocation quality...")
        evaluator = PerformanceEvaluator()
        metrics = evaluator.evaluate_allocation_quality(allocations, resources_df, incidents_df)
        
        # Display results
        print("\n" + "="*50)
        print("📋 ALLOCATION RESULTS")
        print("="*50)
        
        for allocation in allocations[:5]:  # Show first 5
            print(f"🚓 {allocation['resource_id']} → {allocation['incident_id']} "
                  f"(ETA: {allocation['estimated_response_time']:.1f} min)")
        
        if len(allocations) > 5:
            print(f"... and {len(allocations) - 5} more allocations")
        
        print(f"\n📊 Performance Metrics:")
        print(f"   • Average Response Time: {metrics['avg_response_time']:.2f} minutes")
        print(f"   • Resource Utilization: {metrics['resource_utilization']:.2%}")
        print(f"   • Allocation Coverage: {metrics['allocation_coverage']:.2%}")
        print(f"   • Type Matching Rate: {metrics['type_matching_rate']:.2%}")
        print(f"   • Efficiency Score: {metrics['efficiency_score']:.2f}")
        
        print("\n✅ Example completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error running example: {e}")
        return False


def run_simulation_demo():
    """Run a simulation demo"""
    print("🎮 Running simulation demo...")
    
    try:
        from data.data_loader import DataLoader
        from models.linear_optimizer import LinearProgrammingAllocator
        from simulation.emergency_simulator import SimulationEngine
        
        # Load data
        loader = DataLoader()
        resources_df = loader.get_available_resources()
        
        # Create simulation
        print("🏗️  Creating emergency scenario...")
        sim_engine = SimulationEngine()
        scenario = sim_engine.create_scenario('riot', 'medium')
        
        print(f"📋 Created scenario: {scenario.scenario_type} ({len(scenario.initial_incidents)} initial incidents)")
        
        # Run simulation
        print("⚙️  Running simulation...")
        allocator = LinearProgrammingAllocator()
        result = sim_engine.run_simulation(scenario, resources_df, allocator, 'lp')
        
        # Display results
        print("\n" + "="*50)
        print("🎮 SIMULATION RESULTS")
        print("="*50)
        
        metrics = result['metrics']
        print(f"📊 Incidents Resolved: {metrics['incidents_resolved']}/{metrics['total_incidents']}")
        print(f"📊 Resolution Rate: {metrics['resolution_rate']:.2%}")
        print(f"📊 Average Response Time: {metrics['average_response_time']:.2f} minutes")
        print(f"📊 Resource Efficiency: {metrics['resource_efficiency']:.2f}")
        print(f"📊 Priority Satisfaction: {metrics['priority_satisfaction']:.2f}")
        
        print(f"\n🔄 Total Events in Simulation: {len(result['simulation_log'])}")
        print(f"📋 Resource Allocations Made: {len(result['allocation_history'])}")
        
        print("\n✅ Simulation demo completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error running simulation demo: {e}")
        return False


def show_info():
    """Show system information"""
    print("ℹ️  Emergency Resource Allocation System")
    print("="*50)
    print("🎯 AI-based optimization for emergency security planning")
    print("🏗️  Features:")
    print("   • Multiple allocation algorithms (LP, RL, Graph-based)")
    print("   • Emergency scenario simulation")
    print("   • Interactive dashboard")
    print("   • Performance evaluation")
    print("   • Real-time visualization")
    print()
    print("📁 Project Structure:")
    print("   • /data         - Sample datasets and loaders")
    print("   • /models       - ML and optimization algorithms")
    print("   • /simulation   - Emergency scenario engine")
    print("   • /dashboard    - Streamlit web interface")
    print("   • /utils        - Helper functions and evaluation")
    print()
    print("🚀 Quick Start:")
    print("   python run.py --dashboard    # Start web interface")
    print("   python run.py --example     # Run allocation example") 
    print("   python run.py --test        # Run system tests")
    print("   python run.py --simulate    # Run simulation demo")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Emergency Resource Allocation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --dashboard    Start the web dashboard
  python run.py --example     Run a simple allocation example
  python run.py --test        Run system tests
  python run.py --simulate    Run simulation demo
  python run.py --info        Show system information
        """
    )
    
    parser.add_argument(
        "--dashboard", "-d",
        action="store_true",
        help="Start the Streamlit dashboard"
    )
    
    parser.add_argument(
        "--test", "-t",
        action="store_true", 
        help="Run system tests"
    )
    
    parser.add_argument(
        "--example", "-e",
        action="store_true",
        help="Run a simple allocation example"
    )
    
    parser.add_argument(
        "--simulate", "-s",
        action="store_true",
        help="Run simulation demo"
    )
    
    parser.add_argument(
        "--info", "-i",
        action="store_true",
        help="Show system information"
    )
    
    parser.add_argument(
        "--check-deps", "-c",
        action="store_true",
        help="Check if all dependencies are installed"
    )
    
    args = parser.parse_args()
    
    # Show header
    print("🚨 Emergency Resource Allocation System")
    print("=" * 50)
    
    # Handle arguments
    if args.check_deps:
        return check_requirements()
    elif args.info:
        show_info()
        return True
    elif args.test:
        return run_tests()
    elif args.example:
        return run_example()
    elif args.simulate:
        return run_simulation_demo()
    elif args.dashboard:
        if not check_requirements():
            return False
        return run_dashboard()
    else:
        # No arguments provided, show help
        show_info()
        print("\n🔧 Use --help for available commands")
        return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n👋 Interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)
