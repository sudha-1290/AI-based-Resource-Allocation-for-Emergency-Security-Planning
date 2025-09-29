"""
Reinforcement Learning Model for Dynamic Resource Allocation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
import random
from typing import Dict, List, Tuple, Any
import pandas as pd


class ResourceAllocationEnvironment:
    """
    Environment for RL-based resource allocation
    """
    
    def __init__(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame):
        """
        Initialize the environment
        
        Args:
            resources_df: DataFrame containing resource information
            incidents_df: DataFrame containing incident information
        """
        self.resources = resources_df.copy()
        self.incidents = incidents_df.copy()
        self.original_resources = resources_df.copy()
        self.original_incidents = incidents_df.copy()
        
        # State and action space dimensions
        self.n_resources = len(resources_df)
        self.n_incidents = len(incidents_df)
        
        # State: [resource_positions, resource_availability, incident_positions, incident_priorities]
        self.state_dim = (self.n_resources * 3) + (self.n_incidents * 3)  # x,y,available + x,y,priority
        
        # Action: which resource to assign to which incident (or no assignment)
        self.action_dim = self.n_resources * (self.n_incidents + 1)  # +1 for no assignment
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """
        Reset the environment to initial state
        
        Returns:
            Initial state vector
        """
        self.resources = self.original_resources.copy()
        self.incidents = self.original_incidents.copy()
        self.current_time = 0
        self.total_response_time = 0
        self.resolved_incidents = 0
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state representation
        
        Returns:
            State vector as numpy array
        """
        state = []
        
        # Resource states: x, y, availability
        for _, resource in self.resources.iterrows():
            state.extend([
                resource['current_x'],
                resource['current_y'],
                1.0 if resource['is_available'] else 0.0
            ])
        
        # Incident states: x, y, priority_weight
        for _, incident in self.incidents.iterrows():
            priority_weight = 5.0 / incident['priority']  # Higher priority = higher weight
            state.extend([
                incident['location_x'],
                incident['location_y'],
                priority_weight
            ])
        
        return np.array(state, dtype=np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute action and return new state, reward, done flag, and info
        
        Args:
            action: Action to take (resource-incident assignment)
            
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        resource_idx = action // (self.n_incidents + 1)
        incident_idx = action % (self.n_incidents + 1)
        
        reward = 0.0
        info = {'assignment': None}
        
        # Check if valid action
        if resource_idx >= len(self.resources) or incident_idx > len(self.incidents):
            return self._get_state(), -10.0, False, {'assignment': 'invalid'}
        
        # If no assignment (incident_idx == n_incidents)
        if incident_idx == self.n_incidents:
            reward = -0.1  # Small penalty for no action
        else:
            # Try to assign resource to incident
            resource = self.resources.iloc[resource_idx]
            incident = self.incidents.iloc[incident_idx]
            
            if resource['is_available']:
                # Calculate distance and response time
                distance = np.sqrt(
                    (resource['current_x'] - incident['location_x']) ** 2 +
                    (resource['current_y'] - incident['location_y']) ** 2
                )
                
                response_time = distance / (resource['speed_kmh'] / 60.0)  # Convert to minutes
                
                # Calculate reward based on priority and response time
                priority_bonus = 10.0 / incident['priority']  # Higher reward for higher priority
                time_penalty = response_time * 0.1
                
                reward = priority_bonus - time_penalty
                
                # Update resource and incident status
                self.resources.loc[resource_idx, 'is_available'] = False
                self.resources.loc[resource_idx, 'current_x'] = incident['location_x']
                self.resources.loc[resource_idx, 'current_y'] = incident['location_y']
                
                # Mark incident as being handled
                self.incidents = self.incidents.drop(incident.name).reset_index(drop=True)
                self.n_incidents = len(self.incidents)
                
                self.total_response_time += response_time
                self.resolved_incidents += 1
                
                info['assignment'] = f"Resource {resource_idx} -> Incident {incident_idx}"
                info['response_time'] = response_time
            else:
                reward = -5.0  # Penalty for trying to assign unavailable resource
                info['assignment'] = 'unavailable_resource'
        
        # Check if done (all incidents resolved or no available resources)
        available_resources = self.resources['is_available'].sum()
        done = len(self.incidents) == 0 or available_resources == 0
        
        if done and len(self.incidents) == 0:
            reward += 50.0  # Bonus for resolving all incidents
        
        self.current_time += 1
        
        return self._get_state(), reward, done, info


class DQN(nn.Module):
    """
    Deep Q-Network for resource allocation
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(DQN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, x):
        return self.network(x)


class RLResourceAllocator:
    """
    Reinforcement Learning Resource Allocator
    """
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 0.001):
        """
        Initialize RL allocator
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            lr: Learning rate
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Networks
        self.q_network = DQN(state_dim, action_dim).to(self.device)
        self.target_network = DQN(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Hyperparameters
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.gamma = 0.95
        self.batch_size = 32
        
        # Experience replay
        self.Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])
        self.memory = deque(maxlen=10000)
        
        # Update target network
        self.update_target_network()
    
    def update_target_network(self):
        """Update target network with current network weights"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append(self.Experience(state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        Choose action using epsilon-greedy policy
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and random.random() < self.epsilon:
            # Random action
            return random.randint(0, self.q_network.network[-1].out_features - 1)
        
        # Greedy action
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def replay(self):
        """Train the network on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e.state for e in batch]).to(self.device)
        actions = torch.LongTensor([e.action for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in batch]).to(self.device)
        dones = torch.BoolTensor([e.done for e in batch]).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * (~dones))
        
        loss = nn.functional.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def train(self, env: ResourceAllocationEnvironment, episodes: int = 1000) -> List[float]:
        """
        Train the RL agent
        
        Args:
            env: Environment to train on
            episodes: Number of episodes to train
            
        Returns:
            List of episode rewards
        """
        episode_rewards = []
        
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                action = self.act(state, training=True)
                next_state, reward, done, info = env.step(action)
                
                self.remember(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                
                if len(self.memory) > self.batch_size:
                    self.replay()
            
            episode_rewards.append(total_reward)
            
            # Update target network periodically
            if episode % 100 == 0:
                self.update_target_network()
                print(f"Episode {episode}, Reward: {total_reward:.2f}, Epsilon: {self.epsilon:.3f}")
        
        return episode_rewards
    
    def predict_allocation(self, resources_df: pd.DataFrame, incidents_df: pd.DataFrame) -> List[Dict]:
        """
        Predict optimal resource allocation
        
        Args:
            resources_df: Available resources
            incidents_df: Active incidents
            
        Returns:
            List of allocation recommendations
        """
        env = ResourceAllocationEnvironment(resources_df, incidents_df)
        state = env.reset()
        
        allocations = []
        done = False
        
        while not done:
            action = self.act(state, training=False)
            next_state, reward, done, info = env.step(action)
            
            if info.get('assignment') and 'Resource' in str(info.get('assignment')):
                resource_idx = action // (env.n_incidents + 1)
                incident_idx = action % (env.n_incidents + 1)
                
                if incident_idx < len(env.original_incidents):
                    allocation = {
                        'resource_id': env.original_resources.iloc[resource_idx]['resource_id'],
                        'incident_id': env.original_incidents.iloc[incident_idx]['incident_id'],
                        'estimated_response_time': info.get('response_time', 0),
                        'confidence': 1.0 - self.epsilon
                    }
                    allocations.append(allocation)
            
            state = next_state
        
        return allocations


def create_rl_allocator(resources_df: pd.DataFrame, incidents_df: pd.DataFrame) -> RLResourceAllocator:
    """
    Create and initialize RL allocator
    
    Args:
        resources_df: Resources DataFrame
        incidents_df: Incidents DataFrame
        
    Returns:
        Initialized RLResourceAllocator
    """
    env = ResourceAllocationEnvironment(resources_df, incidents_df)
    allocator = RLResourceAllocator(env.state_dim, env.action_dim)
    
    return allocator


if __name__ == "__main__":
    # Test the RL allocator
    from data.data_loader import DataLoader
    
    loader = DataLoader()
    resources_df = loader.get_available_resources()
    incidents_df = loader.get_high_priority_incidents()
    
    print("Creating RL allocator...")
    allocator = create_rl_allocator(resources_df, incidents_df)
    
    print("Training RL allocator...")
    env = ResourceAllocationEnvironment(resources_df, incidents_df)
    rewards = allocator.train(env, episodes=100)
    
    print(f"Training completed. Average reward: {np.mean(rewards[-10:]):.2f}")
    
    print("Testing allocation prediction...")
    allocations = allocator.predict_allocation(resources_df, incidents_df)
    
    for allocation in allocations:
        print(f"Allocation: {allocation}")
