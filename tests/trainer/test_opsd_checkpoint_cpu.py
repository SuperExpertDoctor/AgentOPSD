"""Exercise the real OPSD loop and adapter writer without a Ray cluster."""

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]


def load_module(monkeypatch, path, dependencies):
    for name in dependencies.split():
        monkeypatch.setitem(sys.modules, name, MagicMock())
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_opsd_final_step(monkeypatch):
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo.ray_trainer", MagicMock(RayPPOTrainer=object))
    m = load_module(
        monkeypatch,
        "verl/trainer/ppo/opsd_ray_trainer.py",
        """
        ray verl verl.trainer.ppo.core_algos verl.trainer.ppo.reward verl.trainer.ppo.opsd_utils
        verl.utils.metric verl.utils.torch_functional verl.trainer.ppo.metric_utils verl.utils.model
        verl.utils.tracking agent_system.multi_turn_rollout
    """,
    )
    m._timer.side_effect = lambda *args: nullcontext()
    m.compute_position_id_with_mask.side_effect = lambda mask: (mask.cumsum(-1) - 1).clamp_min(0)
    m.tqdm = Mock()
    config = OmegaConf.create(
        {
            "trainer": dict(project_name="test", experiment_name="test", logger=[], total_epochs=1, val_before_train=False, balance_batch=False, critic_warmup=0, test_freq=8, save_freq=8),
            "data": dict(max_prompt_length=100),
            "actor_rollout_ref": dict(actor=dict(loss_agg_mode="token-mean", use_invalid_action_penalty=False), rollout=dict(n=1, multi_turn=dict(enable=True))),
            "reward_model": dict(launch_reward_fn_async=False),
            "algorithm": dict(opsd=dict(skill_position="user"), use_kl_in_reward=False, adv_estimator="grpo", gamma=1.0, lam=1.0, use_pf_ppo=False, pf_ppo=dict(reweight_method="", weight_pow=1), gigpo=dict(step_advantage_w=1, mode="", enable_similarity=False, similarity_thresh=0.9)),
        }
    )
    trainer = m.OPSDRayTrainer.__new__(m.OPSDRayTrainer)
    trainer.config = config
    trainer.__init__(skill_provider=Mock())
    trainer.total_training_steps = 1
    trainer.train_dataloader = [{}, {}]
    trainer.use_critic = trainer.use_reference_policy = trainer.use_rm = False
    trainer.reward_fn = trainer.val_reward_fn = trainer.envs = object()
    trainer._load_checkpoint = Mock()
    trainer._save_checkpoint = Mock()
    trainer._validate = Mock(return_value={"validation": 1.0})
    trainer.traj_collector = Mock()
    trainer.resource_pool_manager = Mock()
    trainer.tokenizer = Mock()
    trainer.tokenizer.decode.return_value = "<|im_start|>system\nsys<|im_start|>user\nrequest"
    trainer.tokenizer.encode.return_value = [7]
    trainer.tokenizer.pad_token_id = 0
    trainer.skill_provider.get_privileged_info_from_prompt.return_value = "hint"
    trainer.actor_rollout_wg = Mock()
    ones = torch.ones(1, 1)
    batch = Mock(
        non_tensor_batch={},
        meta_info={},
        batch={
            "input_ids": torch.tensor([[2, 3]]),
            "attention_mask": torch.tensor([[1, 1]]),
            "responses": torch.tensor([[3]]),
            "advantages": ones,
            "old_log_probs": -ones,
        },
    )
    batch.union.return_value = batch
    m.adjust_batch.return_value = m.compute_advantage.return_value = batch
    m.compute_response_mask.return_value = ones
    m.compute_reward.return_value = (ones, {})
    m.compute_opsd_token_advantage.return_value = ones * 2
    m.masked_mean.return_value = ones
    trainer.actor_rollout_wg.compute_log_prob.side_effect = [
        SimpleNamespace(batch={"entropys": ones}),
        SimpleNamespace(batch={"old_log_probs": -2 * ones}),
    ]
    trainer.actor_rollout_wg.update_actor.return_value = SimpleNamespace(meta_info={"metrics": {"loss": [1.0]}})
    m.reduce_metrics.return_value = {"loss": 1.0}

    trainer.fit()

    prompt = trainer.tokenizer.encode.call_args.args[0]
    assert "user\n[Privileged Skill Information]\nhint\n\nrequest" in prompt
    assert torch.equal(batch.batch["teacher_log_probs"], -2 * ones)
    assert torch.equal(batch.batch["advantages"], 2 * ones)
    trainer.actor_rollout_wg.update_actor.assert_called_once_with(batch)
    trainer._validate.assert_called_once()
    trainer._save_checkpoint.assert_called_once()
    logged = sys.modules["verl.utils.tracking"].Tracking.return_value.log.call_args.kwargs
    assert logged["step"] == 1 and logged["data"]["loss"] == 1 and logged["data"]["validation"] == 1
    assert trainer.global_steps == 2


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setitem(sys.modules, "verl.single_controller.base", MagicMock(Worker=object))
    monkeypatch.setitem(sys.modules, "verl.single_controller.base.decorator", MagicMock(register=lambda **kw: lambda f: f))
    m = load_module(
        monkeypatch,
        "verl/workers/fsdp_workers.py",
        """
        codetiming peft verl verl.utils verl.utils.torch_functional verl.utils.py_functional
        verl.models.transformers.monkey_patch verl.utils.activation_offload verl.utils.checkpoint.fsdp_checkpoint_manager
        verl.utils.debug verl.utils.flops_counter verl.utils.fs verl.utils.fsdp_utils verl.utils.import_utils
        verl.utils.model verl.workers.sharding_manager.fsdp_ulysses verl.utils.device
    """,
    )
    m.dist = MagicMock()
    m.dist.get_rank.return_value = 0
    m.dist.get_world_size.return_value = 1
    m.dist.all_gather_object.side_effect = lambda errors, local: errors.__setitem__(0, local)
    m.PeftModel = torch.nn.Module
    w = m.ActorRolloutRefWorker.__new__(m.ActorRolloutRefWorker)
    w.rank = 0
    w._is_actor = w._is_lora = w._is_offload_param = True
    w.checkpoint_manager = Mock()
    w.actor_module_fsdp = torch.nn.Module()
    w.actor_module_fsdp.peft_config = {"default": Mock()}
    m.fsdp_version.return_value = 2
    return w, m


@pytest.mark.parametrize("fsdp_version", [1, 2])
@pytest.mark.parametrize("mode", ["empty", "write_error", "success"])
@pytest.mark.parametrize("adapter_only", [False, True])
def test_lora_checkpoint(worker, tmp_path, capsys, mode, fsdp_version, adapter_only):
    w, m = worker
    peft_model = w.actor_module_fsdp
    if fsdp_version == 1:
        m.fsdp_version.return_value = 1
        m.FSDP = MagicMock()
        w.actor_module_fsdp = Mock(_fsdp_wrapped_module=peft_model)
        w.actor_module_fsdp.named_parameters.return_value = []
    params = {} if mode == "empty" else {"model.lora_A.weight": torch.ones(2, 2)}
    m.get_peft_model_state_dict = Mock(return_value=params)
    m.layered_summon_lora_params = Mock(return_value=params)
    if mode == "write_error":
        m.save_file = Mock(side_effect=OSError("disk full"))
    if mode == "success":
        w.save_checkpoint(tmp_path, adapter_only=adapter_only)
        saved = load_file(tmp_path / "lora_adapter" / "adapter_model.safetensors")
        assert torch.equal(saved["model.lora_A.weight"], params["model.lora_A.weight"])
        peft_model.peft_config["default"].save_pretrained.assert_called_once()
        assert "Saved LoRA adapter" in capsys.readouterr().out
    else:
        with pytest.raises(RuntimeError, match="empty|disk full"):
            w.save_checkpoint(tmp_path, adapter_only=adapter_only)
        assert "Saved LoRA adapter" not in capsys.readouterr().out
    if adapter_only:
        w.checkpoint_manager.save_adapter_checkpoint.assert_called_once_with(local_path=tmp_path, global_step=0)
        w.checkpoint_manager.save_checkpoint.assert_not_called()
    else:
        w.checkpoint_manager.save_checkpoint.assert_called_once()
        w.checkpoint_manager.save_adapter_checkpoint.assert_not_called()
    if adapter_only and fsdp_version == 1:
        m.layered_summon_lora_params.assert_called_once_with(w.actor_module_fsdp)
        m.FSDP.summon_full_params.assert_not_called()
    m.offload_fsdp_model_to_cpu.assert_called_once_with(w.actor_module_fsdp)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("adapter_only", [False, True])
def test_lora_checkpoint_reports_remote_error(worker, tmp_path, capsys, rank, adapter_only):
    w, m = worker
    m.dist.get_world_size.return_value = 2
    m.dist.get_rank.return_value = rank
    param = Mock()
    param.full_tensor.return_value = torch.ones(1)
    m.get_peft_model_state_dict = Mock(return_value={"model.lora_A.weight": param})
    m.dist.all_gather_object.side_effect = lambda errors, local: errors.__setitem__(1 - rank, "remote failure")

    with pytest.raises(RuntimeError, match="remote failure"):
        w.save_checkpoint(tmp_path, adapter_only=adapter_only)

    param.full_tensor.assert_called_once()
    if rank != 0:
        assert not (tmp_path / "lora_adapter").exists()
    assert "Saved LoRA adapter" not in capsys.readouterr().out
