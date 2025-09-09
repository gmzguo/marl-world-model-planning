#!/usr/bin/env python
# python standard libraries
import os
from pathlib import Path
import sys
import socket

# third-party packages
import numpy as np
import setproctitle
import torch
import wandb

# code repository sub-packages
from onpolicy.config import get_config
from onpolicy.envs.football.Football_Env import FootballEnv
from onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv


def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Football":
                env = FootballEnv(all_args)
            else:
                print("Can not support the " +
                      all_args.env_name + " environment.")
                raise NotImplementedError
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    if all_args.n_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        return SubprocVecEnv([get_env_fn(i) for i in range(
            all_args.n_rollout_threads)])


def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Football":
                env = FootballEnv(all_args)
            else:
                print("Can not support the " +
                      all_args.env_name + " environment.")
                raise NotImplementedError
            env.seed(all_args.seed * 50000 + rank * 10000)
            return env
        return init_env
    if all_args.n_eval_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        return SubprocVecEnv([get_env_fn(i) for i in range(
            all_args.n_eval_rollout_threads)])


def parse_args(args, parser):
    parser.add_argument("--scenario_name", type=str,
                        default="academy_3_vs_1_with_keeper", 
                        help="which scenario to run on.")
    parser.add_argument("--num_agents", type=int, default=3,
                        help="number of controlled players.")
    parser.add_argument("--representation", type=str, default="simple115v2", 
                        choices=["simple115v2", "extracted", "pixels_gray", 
                                 "pixels"],
                        help="representation used to build the observation.")
    parser.add_argument("--rewards", type=str, default="scoring", 
                        help="comma separated list of rewards to be added.")
    parser.add_argument("--smm_width", type=int, default=96,
                        help="width of super minimap.")
    parser.add_argument("--smm_height", type=int, default=72,
                        help="height of super minimap.")
    parser.add_argument("--remove_redundancy", action="store_true", 
                        default=False, 
                        help="by default False. If True, remove redundancy features")
    parser.add_argument("--zero_feature", action="store_true", 
                        default=False, 
                        help="by default False. If True, replace -1 by 0")
    parser.add_argument("--eval_deterministic", action="store_false", 
                        default=True, 
                        help="by default True. If False, sample action according to probability")
    parser.add_argument("--share_reward", action='store_false', 
                        default=True, 
                        help="by default true. If false, use different reward for each agent.")

    parser.add_argument("--save_videos", action="store_true", default=False, 
                        help="by default, do not save render video. If set, save video.")
    parser.add_argument("--video_dir", type=str, default="", 
                        help="directory to save videos.")
    parser.add_argument("--detailed_obs_size", type=int, default=None, help="detailed observation size")
    parser.add_argument("--attention_obs_encoding", action='store_true', default=False)
    parser.add_argument("--attention_num_heads", type=int, default=4)
    parser.add_argument("--use_transformer_temporal", action='store_true', default=False)
    parser.add_argument("--max_sequence_length", type=int, default=50)
    
    # World Model Arguments
    parser.add_argument("--train_world_model", action="store_true", default=False,
                        help="whether to train centralized world model alongside MAPPO")
    parser.add_argument("--world_model_hidden_dim", type=int, default=256,
                        help="hidden dimension for world model GRU")
    parser.add_argument("--world_model_latent_dim", type=int, default=128,
                        help="latent dimension for world model encoders")
    parser.add_argument("--world_model_num_layers", type=int, default=2,
                        help="number of GRU layers in world model")
    parser.add_argument("--world_model_lr", type=float, default=1e-3,
                        help="learning rate for world model")
    parser.add_argument("--world_model_update_freq", type=int, default=1,
                        help="how often to update world model (every N PPO updates)")
    parser.add_argument("--world_model_max_seq_len", type=int, default=10,
                        help="maximum sequence length for world model training")
    parser.add_argument("--world_model_predict_reward", action="store_true", default=True,
                        help="whether world model should predict rewards")
    parser.add_argument("--world_model_predict_done", action="store_true", default=True,
                        help="whether world model should predict done flags")
    parser.add_argument("--world_model_save_freq", type=int, default=100,
                        help="how often to save world model checkpoint (episodes)")
    parser.add_argument("--use_joint_actions", action="store_true", default=False,
                        help="whether to use joint actions for world model training")
    parser.add_argument("--world_model_log_interval", type=int, default=None,
                        help="logging interval for world model losses (steps). If None, defaults to log_interval // 4")
    parser.add_argument("--world_model_eval_deterministic_first", action="store_true", default=False,
                        help="whether world model evaluation should include deterministic action as first candidate")
    parser.add_argument("--world_model_eval_use_top_k", action="store_true", default=False,
                        help="whether to use top-k most likely actions instead of sampling for world model evaluation")
    parser.add_argument("--world_model_reward_loss_weight", type=float, default=1.0,
                        help="weight for reward prediction loss in world model")
    parser.add_argument("--world_model_done_loss_weight", type=float, default=0.1,
                        help="weight for done prediction loss in world model")
    parser.add_argument("--world_model_eval_candidates", type=int, default=3,
                        help="number of action candidates per agent for world model evaluation")
    parser.add_argument("--world_model_eval_num_samples", type=int, default=5,
                        help="number of samples for stochastic world model evaluation")
    parser.add_argument("--use_stochastic_world_model", action="store_true", default=False,
                        help="whether to use stochastic world model instead of deterministic")
    parser.add_argument("--world_model_stochastic_dim", type=int, default=32,
                        help="stochastic latent dimension for VAE world model")
    parser.add_argument("--world_model_beta", type=float, default=1.0,
                        help="KL divergence weight for stochastic world model")
    parser.add_argument("--world_model_beta_schedule", type=str, default="constant",
                        choices=["constant", "linear", "cyclical"],
                        help="beta scheduling strategy for KL loss")
    parser.add_argument("--world_model_beta_max", type=float, default=1.0,
                        help="maximum beta value for scheduling")
    parser.add_argument("--world_model_beta_min", type=float, default=0.0,
                        help="minimum beta value for scheduling")

    # Replay Buffer Arguments for World Model Integration
    parser.add_argument("--world_model_buffer_size", type=int, default=10000,
                        help="maximum size of world model replay buffer")
    parser.add_argument("--world_model_max_episode_length", type=int, default=1000,
                        help="maximum episode length for world model buffer")
    parser.add_argument("--world_model_frame_stack", type=int, default=1,
                        help="number of frames to stack for world model observations")
    parser.add_argument("--world_model_use_per", action="store_true", default=False,
                        help="whether to use prioritized experience replay for world model")
    parser.add_argument("--world_model_per_alpha", type=float, default=0.6,
                        help="alpha parameter for prioritized experience replay")
    parser.add_argument("--world_model_per_beta", type=float, default=0.4,
                        help="beta parameter for prioritized experience replay")
    parser.add_argument("--world_model_normalize_obs", action="store_true", default=False,
                        help="whether to normalize observations in world model buffer")
    parser.add_argument("--world_model_normalize_rewards", action="store_true", default=False,
                        help="whether to normalize rewards in world model buffer")
    parser.add_argument("--world_model_batch_size", type=int, default=32,
                        help="batch size for world model training")

    # Integration Testing Arguments
    parser.add_argument("--world_model_test_mode", action="store_true", default=False,
                        help="enable test mode for world model integration")
    parser.add_argument("--world_model_test_episodes", type=int, default=10,
                        help="number of episodes to collect for testing")
    parser.add_argument("--world_model_debug_buffer", action="store_true", default=False,
                        help="enable debug output for replay buffer operations")
    parser.add_argument("--world_model_disable_training", action="store_true", default=False,
                        help="disable world model training (only collect data)")
    parser.add_argument("--world_model_horizon", type=int, default=5,
                        help="horizon for world model training")
    parser.add_argument("--world_model_train_epochs", type=int, default=10,
                        help="number of epochs to train world model per training step")
    parser.add_argument("--eval_with_pretrained_world_model", action="store_true", default=False,
                        help="evaluate with world model")
    parser.add_argument('--world_model_dir', type=str, default=None,
                       help='Directory containing trained world model')

    all_args = parser.parse_known_args(args)[0]

    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    if all_args.algorithm_name == "rmappo":
        print("u are choosing to use rmappo, we set use_recurrent_policy to be True")
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
    elif all_args.algorithm_name == "mappo":
        print("u are choosing to use mappo, we set use_recurrent_policy & use_naive_recurrent_policy to be False")
        all_args.use_recurrent_policy = False 
        all_args.use_naive_recurrent_policy = False
    elif all_args.algorithm_name == "ippo":
        print("u are choosing to use ippo, we set use_centralized_V to be False. Note that GRF is a fully observed game, so ippo is rmappo.")
        all_args.use_centralized_V = False
    else:
        raise NotImplementedError

    # World model setup and validation
    if all_args.train_world_model:
        model_type = "Stochastic" if all_args.use_stochastic_world_model else "Deterministic"
        print(f"🌍 {model_type} World Model Training Enabled")
        print(f"   Hidden Dim: {all_args.world_model_hidden_dim}")
        print(f"   Latent Dim: {all_args.world_model_latent_dim}")
        if all_args.use_stochastic_world_model:
            print(f"   Stochastic Dim: {all_args.world_model_stochastic_dim}")
            print(f"   Beta (KL weight): {all_args.world_model_beta}")
            print(f"   Beta Schedule: {all_args.world_model_beta_schedule}")
            print(f"   Eval Samples: {all_args.wm_eval_num_samples}")
        print(f"   Learning Rate: {all_args.world_model_lr}")
        print(f"   Update Frequency: {all_args.world_model_update_freq}")
        print(f"   Max Sequence Length: {all_args.world_model_max_seq_len}")
        print(f"   Predict Rewards: {all_args.world_model_predict_reward}")
        print(f"   Predict Done: {all_args.world_model_predict_done}")
        print(f"   Reward Loss Weight: {all_args.world_model_reward_loss_weight}")
        print(f"   Done Loss Weight: {all_args.world_model_done_loss_weight}")
        print(f"   Training Epochs: {all_args.world_model_train_epochs}")
        
        # World model logging interval
        if all_args.world_model_log_interval is not None:
            print(f"   Loss Log Interval: {all_args.world_model_log_interval} steps")
        else:
            print(f"   Loss Log Interval: log_interval // 4 (auto-configured)")
        
        # World model evaluation settings
        print(f"   Eval Candidates per Agent: {all_args.world_model_eval_candidates}")
        print(f"   Eval Use Top-K: {all_args.world_model_eval_use_top_k}")
        print(f"   Eval Deterministic First: {all_args.world_model_eval_deterministic_first}")
        if all_args.world_model_eval_use_top_k:
            print(f"   → Using top-{all_args.world_model_eval_candidates} most likely actions from policy")
        elif all_args.world_model_eval_deterministic_first:
            print(f"   → Using deterministic + {all_args.world_model_eval_candidates-1} sampled actions")
        else:
            print(f"   → Using {all_args.world_model_eval_candidates} sampled actions (original)")

        # Replay Buffer Parameters
        # print(f"")
        # print(f"   🗂️  Replay Buffer Parameters:")
        # print(f"   Buffer Size: {all_args.world_model_buffer_size}")
        # print(f"   Max Episode Length: {all_args.world_model_max_episode_length}")
        # print(f"   Frame Stack: {all_args.world_model_frame_stack}")
        # print(f"   Use Prioritized ER: {all_args.world_model_use_per}")
        # if all_args.world_model_use_per:
        #     print(f"   PER Alpha: {all_args.world_model_per_alpha}")
        #     print(f"   PER Beta: {all_args.world_model_per_beta}")
        # print(f"   Normalize Observations: {all_args.world_model_normalize_obs}")
        # print(f"   Normalize Rewards: {all_args.world_model_normalize_rewards}")
        # print(f"   Training Batch Size: {all_args.world_model_batch_size}")

        # Integration Testing Parameters
        if all_args.world_model_test_mode:
            print(f"")
            print(f"   🧪 Integration Test Mode:")
            print(f"   Test Mode: {all_args.world_model_test_mode}")
            print(f"   Test Episodes: {all_args.world_model_test_episodes}")
            print(f"   Debug Buffer: {all_args.world_model_debug_buffer}")
            print(f"   Disable Training: {all_args.world_model_disable_training}")
            if all_args.world_model_disable_training:
                print(f"   → Only collecting data, no training")
        
        # Ensure world model sequence length doesn't exceed data chunk length
        if hasattr(all_args, 'data_chunk_length') and all_args.world_model_max_seq_len > all_args.data_chunk_length:
            print(f"⚠️  Warning: world_model_max_seq_len ({all_args.world_model_max_seq_len}) > data_chunk_length ({all_args.data_chunk_length})")
            print(f"   Setting world_model_max_seq_len to {all_args.data_chunk_length}")
            all_args.world_model_max_seq_len = all_args.data_chunk_length
        
        # World model works best with recurrent policies
        if not all_args.use_recurrent_policy:
            print("⚠️  Warning: World model training is enabled but use_recurrent_policy is False")
            print("   World model training works best with recurrent policies for sequence modeling")
    else:
        print("🌍 World Model Training Disabled")

    # cuda
    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    # run dir
    run_dir = Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[
                   0] + "/results") / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    # wandb
    if all_args.use_wandb:
        run = wandb.init(config=all_args,
                         project=all_args.env_name,
                         entity=all_args.user_name,
                         notes=socket.gethostname(),
                         name="-".join([
                            all_args.algorithm_name,
                            all_args.experiment_name,
                            "seed" + str(all_args.seed)
                         ]),
                         group=all_args.scenario_name,
                         dir=str(run_dir),
                         job_type="training",
                         reinit=True)
    else:
        if not run_dir.exists():
            curr_run = 'run1'
        else:
            exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in run_dir.iterdir() if str(folder.name).startswith('run')]
            if len(exst_run_nums) == 0:
                curr_run = 'run1'
            else:
                curr_run = 'run%i' % (max(exst_run_nums) + 1)
        run_dir = run_dir / curr_run
        if not run_dir.exists():
            os.makedirs(str(run_dir))

    setproctitle.setproctitle("-".join([
        all_args.env_name, 
        all_args.scenario_name, 
        all_args.algorithm_name, 
        all_args.experiment_name
    ]) + "@" + all_args.user_name)
    
    # seed
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    # env init
    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None
    num_agents = all_args.num_agents

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir
    }

    # run experiments
    if all_args.share_policy:
        from onpolicy.runner.shared.football_runner import FootballRunner as Runner
    else:
        from onpolicy.runner.separated.football_runner import FootballRunner as Runner

    runner = Runner(config)
    runner.run()
    
    # post process
    envs.close()
    if all_args.use_eval and eval_envs is not envs:
        eval_envs.close()

    if all_args.use_wandb:
        run.finish()
    else:
        runner.writter.export_scalars_to_json(str(runner.log_dir + '/summary.json'))
        runner.writter.close()


if __name__ == "__main__":
    main(sys.argv[1:])
