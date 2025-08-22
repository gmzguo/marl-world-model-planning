#!/usr/bin/env python3

import gfootball.env as football_env
import numpy as np

def test_observation_format():
    """Test the observation format from gfootball"""
    try:
        # Create a simple environment
        env = football_env.create_environment(
            env_name='academy_empty_goal_close',
            representation='simple115v2',
            number_of_left_players=1,
            number_of_right_players=0,
            rewards='scoring'
        )
        
        print("Environment created successfully")
        
        # Reset the environment
        obs = env.reset()
        print(f"Observation type: {type(obs)}")
        print(f"Observation shape: {np.array(obs).shape if hasattr(obs, 'shape') else 'No shape'}")
        
        if isinstance(obs, list):
            print(f"Observation is a list with {len(obs)} elements")
            if len(obs) > 0:
                print(f"First element type: {type(obs[0])}")
                if isinstance(obs[0], dict):
                    print(f"First element keys: {list(obs[0].keys())}")
                else:
                    print(f"First element: {obs[0]}")
        elif isinstance(obs, dict):
            print(f"Observation keys: {list(obs.keys())}")
        else:
            print(f"Observation: {obs}")
            
        env.close()
        print("Test completed successfully")
        
    except Exception as e:
        print(f"Error during test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_observation_format()

