"""
Main entry point for OPSD (Bayesian Value Recursion for Token-Level Credit
Assignment) training. Based on main_rlsd.py with OPSD-specific extensions.
"""

import os
import sys

import hydra
import ray
from omegaconf import OmegaConf

from verl.trainer.device_utils import configure_training_devices, validate_tensor_parallel_size
from verl.trainer.agentopsd_cleanup import RUN_ID_ENV, cleanup_runtime_resources


@hydra.main(config_path="config", config_name="agentopsd_trainer", version_base=None)
def main(config):
    run_opsd(config)


def run_opsd(config) -> None:
    runner = None
    ray_started_here = False
    os.environ.setdefault(RUN_ID_ENV, f"agentopsd-{os.getpid()}")
    try:
        device_selection = configure_training_devices(config.trainer)
        validate_tensor_parallel_size(
            device_selection,
            config.actor_rollout_ref.rollout.tensor_model_parallel_size,
        )
        print(
            "[device] backend={} requested={} resolved_physical_gpu_ids={} "
            "n_gpus_per_node={} nnodes={}".format(
                device_selection.device_name,
                device_selection.requested_device,
                device_selection.device_ids,
                device_selection.n_gpus_per_node,
                device_selection.nnodes,
            )
        )

        local_assets = config.get("local_assets")
        if local_assets is not None:
            alfworld_dir = local_assets.get("alfworld_dir")
            if alfworld_dir:
                os.environ["ALFWORLD_DATA"] = os.path.abspath(
                    os.path.expanduser(os.path.expandvars(str(alfworld_dir)))
                )

        if not ray.is_initialized():
            from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

            default_runtime_env = get_ppo_ray_runtime_env()
            ray_init_kwargs = config.get("ray_init", {})
            runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

            runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
            runtime_env = OmegaConf.to_container(runtime_env, resolve=True)
            runtime_env["env_vars"] = {
                key: str(value)
                for key, value in runtime_env.get("env_vars", {}).items()
                if value is not None
            }
            runtime_env["env_vars"][RUN_ID_ENV] = os.environ[RUN_ID_ENV]
            ray_init_kwargs = OmegaConf.to_container(
                OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env}),
                resolve=True,
            )
            print(f"ray init kwargs: {ray_init_kwargs}")
            ray_started_here = True
            ray.init(**ray_init_kwargs)

        runner = OPSDTaskRunner.remote()
        ray.get(runner.run.remote(config))
    finally:
        if runner is not None:
            try:
                ray.kill(runner, no_restart=True)
            except TypeError:
                try:
                    ray.kill(runner)
                except Exception as exc:
                    print(f"[cleanup] runner kill failed: {exc}", file=sys.stderr, flush=True)
            except Exception as exc:
                print(f"[cleanup] runner kill failed: {exc}", file=sys.stderr, flush=True)
        if ray_started_here:
            try:
                if ray.is_initialized():
                    ray.shutdown()
            except Exception as exc:
                print(f"[cleanup] Ray shutdown failed: {exc}", file=sys.stderr, flush=True)


@ray.remote(num_cpus=1)
class OPSDTaskRunner:
    def run(self, config):
        resources = {"trainer": None, "envs": None, "val_envs": None}
        try:
            return self._run(config, resources)
        finally:
            cleanup_errors = cleanup_runtime_resources(
                trainer=resources["trainer"],
                envs=(resources["envs"], resources["val_envs"]),
                ray_module=ray,
            )
            for error in cleanup_errors:
                print(f"[cleanup] {error}", file=sys.stderr, flush=True)

    def _run(self, config, resources):
        from pprint import pprint

        from omegaconf import OmegaConf

        from verl.utils.fs import copy_to_local
        from verl.trainer.ppo.method_meta import METHOD_DISPLAY_NAME

        print(f"===== Launching {METHOD_DISPLAY_NAME} (internal name: opsd) training =====")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge

            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
            assert config.critic.strategy in ["fsdp", "fsdp2"]
            from verl.single_controller.ray import RayWorkerGroup
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = (
                AsyncActorRolloutRefWorker
                if config.actor_rollout_ref.rollout.mode == "async"
                else ActorRolloutRefWorker
            )
            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == "megatron":
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = ActorRolloutRefWorker
            ray_worker_group_cls = NVMegatronRayWorkerGroup

        else:
            raise NotImplementedError

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        if config.reward_model.enable:
            if config.reward_model.strategy in ["fsdp", "fsdp2"]:
                from verl.workers.fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_manager_name = config.reward_model.get("reward_manager", "episode")
        if reward_manager_name == "episode":
            from agent_system.reward_manager import EpisodeRewardManager

            reward_manager_cls = EpisodeRewardManager
        else:
            raise NotImplementedError

        reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
        val_reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        assert config.actor_rollout_ref.rollout.n == 1, (
            "In verl, actor_rollout_ref.rollout.n>1 is for GRPO. "
            "In verl+env, we keep n=1, and achieve GRPO by env.rollout.n"
        )

        from agent_system.multi_turn_rollout import TrajectoryCollector

        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # Load skill provider for OPSD
        from verl.trainer.ppo.opsd_utils import SkillProvider

        skills_dir = config.algorithm.opsd.get("skills_dir", "skills/alfworld")
        skill_all = config.algorithm.opsd.get("skill_all", False)
        skill_provider = SkillProvider(skills_dir=skills_dir, skill_all=skill_all)
        print(f"[OPSD] Loaded skills from {skills_dir}")
        print(f"[OPSD] Available skills: {list(skill_provider.skill_contents.keys())}")
        print(f"[OPSD] Task-to-skill mapping: {skill_provider.task_to_skill}")

        from verl.trainer.ppo.opsd_ray_trainer import OPSDRayTrainer

        trainer = OPSDRayTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.device,
            traj_collector=traj_collector,
            envs=None,
            val_envs=None,
            skill_provider=skill_provider,
        )
        resources["trainer"] = trainer

        # Reserve and initialize the GPU workers before starting the many
        # CPU-backed ALFWorld actors. This avoids delaying Ray's register
        # center while hundreds of environment processes are importing data.
        trainer.init_workers()

        from agent_system.environments import make_envs

        envs, val_envs = make_envs(config)
        resources["envs"] = envs
        resources["val_envs"] = val_envs
        trainer.envs = envs
        trainer.val_envs = val_envs
        trainer.fit()


if __name__ == "__main__":
    main()
